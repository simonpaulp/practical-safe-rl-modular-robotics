#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# Must run before jax import
xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_triton_gemm_any=True" not in xla_flags:
    xla_flags = f"{xla_flags} --xla_gpu_triton_gemm_any=True".strip()
os.environ["XLA_FLAGS"] = xla_flags
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
import numpy as np
from brax.training import checkpoint as brax_checkpoint
from brax.training import networks as brax_networks
from brax.training.agents.ppo import networks as ppo_networks
from ml_collections import config_dict

_KERNEL_INITIALIZER_FN_KEYWORDS = (
    "policy_network_kernel_init_fn",
    "value_network_kernel_init_fn",
    "q_network_kernel_init_fn",
    "mean_kernel_init_fn",
)

LogInfoFn = Callable[[str], None]


@dataclass(frozen=True)
class PolicyMetadata:
    checkpoint_path: Path
    policy_obs_key: str
    observation_shape: tuple[int, ...]
    action_size: int
    normalize_observations: bool
    dummy_action: np.ndarray


def _load_ppo_network_config(
    checkpoint_path: str | Path,
) -> config_dict.ConfigDict:
    """Load ppo_network_config.json.

    We do not use brax.training.checkpoint.load_config() because some Brax
    versions crash when an initializer field is null.

    The conversion below mirrors the official loader, but skips registry lookup
    for None initializer fields. The returned ConfigDict can still be passed
    directly into brax_checkpoint.get_network(), so the actual network
    reconstruction, including observation normalization, is delegated to Brax.
    """
    checkpoint_path = Path(checkpoint_path)
    config_path = checkpoint_path / "ppo_network_config.json"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Expected PPO network config at {config_path}, but the file does not exist."
        )

    with config_path.open("r", encoding="utf-8") as file:
        loaded_dict = json.load(file)

    if "network_factory_kwargs" not in loaded_dict:
        raise ValueError(
            f"{config_path} does not contain required key 'network_factory_kwargs'."
        )

    if "normalize_observations" not in loaded_dict:
        raise ValueError(
            f"{config_path} does not contain required key 'normalize_observations'."
        )

    network_factory_kwargs = loaded_dict["network_factory_kwargs"]

    activation_name = network_factory_kwargs.get("activation")
    if activation_name is not None:
        if activation_name not in brax_networks.ACTIVATION:
            available_activations = sorted(brax_networks.ACTIVATION.keys())
            raise ValueError(
                f"Unsupported activation in {config_path}: {activation_name!r}. "
                f"Available Brax activations: {available_activations}"
            )

        network_factory_kwargs["activation"] = brax_networks.ACTIVATION[activation_name]

    for initializer_field_name in _KERNEL_INITIALIZER_FN_KEYWORDS:
        if initializer_field_name not in network_factory_kwargs:
            continue

        initializer_name = network_factory_kwargs[initializer_field_name]
        if initializer_name is None:
            continue

        if initializer_name not in brax_networks.KERNEL_INITIALIZER:
            available_initializers = sorted(brax_networks.KERNEL_INITIALIZER.keys())
            raise ValueError(
                f"Unsupported kernel initializer for {initializer_field_name} in "
                f"{config_path}: {initializer_name!r}. "
                f"Available Brax initializers: {available_initializers}"
            )

        network_factory_kwargs[initializer_field_name] = (
            brax_networks.KERNEL_INITIALIZER[initializer_name]
        )

    return config_dict.create(**loaded_dict)


def _extract_observation_shape(
    ppo_network_config: config_dict.ConfigDict,
    policy_obs_key: str,
) -> tuple[int, ...]:
    observation_size = ppo_network_config.to_dict()["observation_size"]

    if policy_obs_key not in observation_size:
        raise ValueError(
            f"Policy obs key {policy_obs_key!r} not found in checkpoint observation "
            f"config. Available keys: {sorted(observation_size.keys())}"
        )

    observation_entry = observation_size[policy_obs_key]

    if isinstance(observation_entry, dict):
        if "shape" not in observation_entry:
            raise ValueError(
                f"Observation config entry for {policy_obs_key!r} is a dict but has "
                f"no 'shape' key: {observation_entry}"
            )

        return tuple(int(dim) for dim in observation_entry["shape"])

    if hasattr(observation_entry, "shape"):
        return tuple(int(dim) for dim in observation_entry.shape)

    return tuple(int(dim) for dim in observation_entry)


class BraxPpoPolicy:
    """Loaded Brax PPO class: It only loads the checkpoint, reconstructs the Brax network,
    validates the observation/action interface, JIT-compiles the inference function, and exposes forward_pass().
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        policy_obs_key_override: str | None = None,
        rng_seed: int = 0,
        log_info: LogInfoFn | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.is_dir():
            raise FileNotFoundError(
                "Checkpoint path does not exist or is not a directory: "
                f"{self.checkpoint_path}"
            )

        self._rng_key = jax.random.PRNGKey(rng_seed)

        ppo_network_config = _load_ppo_network_config(self.checkpoint_path)
        network_factory_kwargs = ppo_network_config.to_dict()["network_factory_kwargs"]

        self._policy_obs_key = (
            policy_obs_key_override
            if policy_obs_key_override is not None
            else network_factory_kwargs.get("policy_obs_key", "state")
        )
        self._observation_shape = _extract_observation_shape(
            ppo_network_config,
            self._policy_obs_key,
        )
        self._action_size = int(ppo_network_config.action_size)

        params = brax_checkpoint.load(self.checkpoint_path)
        self._validate_normalizer_params(params, self._policy_obs_key)

        # brax_checkpoint.get_network() applies running_statistics.normalize as
        # the preprocess_observations_fn when normalize_observations=True in the
        # checkpoint.
        ppo_network = brax_checkpoint.get_network(
            ppo_network_config,
            ppo_networks.make_ppo_networks,
        )

        inference_fn = ppo_networks.make_inference_fn(ppo_network)(
            params,
            deterministic=True,
        )
        self._jit_inference_fn = jax.jit(inference_fn)

        dummy_action = self._warmup_and_validate_action_shape()

        self.metadata = PolicyMetadata(
            checkpoint_path=self.checkpoint_path,
            policy_obs_key=self._policy_obs_key,
            observation_shape=self._observation_shape,
            action_size=self._action_size,
            normalize_observations=bool(ppo_network_config.normalize_observations),
            dummy_action=dummy_action,
        )

        if log_info is not None:
            log_info(
                "Successfully loaded policy. "
                f"checkpoint_path={self.metadata.checkpoint_path}, "
                f"policy_obs_key={self.metadata.policy_obs_key!r}, "
                f"observation_shape={self.metadata.observation_shape}, "
                f"action_size={self.metadata.action_size}, "
                f"normalize_observations={self.metadata.normalize_observations}, "
                f"dummy_action={self.metadata.dummy_action}"
            )

    @property
    def policy_obs_key(self) -> str:
        return self._policy_obs_key

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return self._observation_shape

    @property
    def action_size(self) -> int:
        return self._action_size

    def forward_pass(self, obs: np.ndarray) -> np.ndarray:
        """Run one deterministic policy forward pass.

        The observation shape must match the policy observation shape from the
        checkpoint. The returned action is clipped to [-1, 1].
        """
        obs = np.asarray(obs, dtype=np.float32)

        if tuple(obs.shape) != self._observation_shape:
            raise ValueError(
                f"Observation has shape {tuple(obs.shape)}, expected "
                f"{self._observation_shape}."
            )

        obs_jax = jnp.asarray(obs, dtype=jnp.float32)
        action, _ = self._jit_inference_fn(
            {self._policy_obs_key: obs_jax},
            self._rng_key,
        )

        clipped_action = jnp.clip(action, -1.0, 1.0)
        return np.asarray(jax.device_get(clipped_action), dtype=np.float32)

    @staticmethod
    def _validate_normalizer_params(
        params: object,
        policy_obs_key: str,
    ) -> None:
        normalizer_params = params[0]
        normalizer_mean = getattr(normalizer_params, "mean", None)

        if isinstance(normalizer_mean, dict) and policy_obs_key not in normalizer_mean:
            raise ValueError(
                f"Normalizer params do not contain obs key {policy_obs_key!r}. "
                f"Available normalizer keys: {sorted(normalizer_mean.keys())}"
            )

    def _warmup_and_validate_action_shape(self) -> np.ndarray:
        dummy_obs = {
            self._policy_obs_key: jnp.zeros(
                self._observation_shape,
                dtype=jnp.float32,
            )
        }

        dummy_action, _ = self._jit_inference_fn(dummy_obs, self._rng_key)
        dummy_action.block_until_ready()

        if tuple(dummy_action.shape) != (self._action_size,):
            raise ValueError(
                f"Policy dummy action has shape {tuple(dummy_action.shape)}, expected "
                f"{(self._action_size,)}."
            )

        return np.asarray(jax.device_get(dummy_action), dtype=np.float32)
