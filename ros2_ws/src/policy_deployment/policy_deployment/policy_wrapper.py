#!/usr/bin/env python3

import json
import os
from pathlib import Path

# Keep the important runtime environment behavior close to train_jax_ppo.py.
# These must be set before importing jax.
xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_triton_gemm_any=True" not in xla_flags:
    xla_flags = f"{xla_flags} --xla_gpu_triton_gemm_any=True".strip()
os.environ["XLA_FLAGS"] = xla_flags
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from brax.training import checkpoint as brax_checkpoint
from brax.training import networks as brax_networks
from brax.training.agents.ppo import networks as ppo_networks
from geometry_msgs.msg import PoseStamped
from ml_collections import config_dict
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

JOINT_STATE_TOPIC = "/joint_states"
TCP_POSE_TOPIC = "/current_pose"
ACTION_TOPIC = "/target_joint"

CHECKPOINT_DIR_NAME = "RobcoReach-20260621-092633-step-000062259200"

FREQ_IN_HZ = 100.0

JOINT_LIMIT_IN_RAD = 4.7124
ACTION_SCALE = 0.02

JOINT_NAMES = (
    "joint0_joint",
    "joint1_joint",
    "joint2_joint",
    "joint3_joint",
    "joint4_joint",
    "joint5_joint",
)

NUM_ARM_JOINTS = len(JOINT_NAMES)

# This must match the target coordinates placed into the observation during
# deployment. The policy will behave as if this is the active reach target.
TARGET_POS_IN_M = np.array([0.35, -0.28, 0.7], dtype=np.float32)

_KERNEL_INITIALIZER_FN_KEYWORDS = (
    "policy_network_kernel_init_fn",
    "value_network_kernel_init_fn",
    "q_network_kernel_init_fn",
    "mean_kernel_init_fn",
)


def _load_ppo_network_config(
    checkpoint_path: str | Path,
) -> config_dict.ConfigDict:
    """Loads ppo_network_config.json using brax. We do not use brax.training.checkpoint.load_config()
    because the installed Brax version crashes when an initializer field is null.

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

    with config_path.open("r", encoding="utf-8") as f:
        loaded_dict = json.load(f)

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

    for init_fn_name in _KERNEL_INITIALIZER_FN_KEYWORDS:
        if init_fn_name not in network_factory_kwargs:
            continue

        initializer_name = network_factory_kwargs[init_fn_name]
        if initializer_name is None:
            continue

        if initializer_name not in brax_networks.KERNEL_INITIALIZER:
            available_initializers = sorted(brax_networks.KERNEL_INITIALIZER.keys())
            raise ValueError(
                f"Unsupported kernel initializer for {init_fn_name} in "
                f"{config_path}: {initializer_name!r}. "
                f"Available Brax initializers: {available_initializers}"
            )

        network_factory_kwargs[init_fn_name] = brax_networks.KERNEL_INITIALIZER[
            initializer_name
        ]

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


class PolicyWrapper(Node):
    def __init__(
        self,
        joint_state_topic: str,
        tcp_pose_topic: str,
        action_topic: str,
        path_to_checkpoint: str | Path,
        freq_in_hz: float,
    ) -> None:
        super().__init__("policy_wrapper")

        self.create_subscription(
            JointState,
            joint_state_topic,
            self._joint_state_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PoseStamped,
            tcp_pose_topic,
            self._tcp_pose_callback,
            qos_profile_sensor_data,
        )
        self.action_publisher = self.create_publisher(JointState, action_topic, 10)

        self.policy_obs_key = "state"
        self.observation_shape: tuple[int, ...] | None = None
        self.action_size: int | None = None

        self.inference_rng_key = jax.random.PRNGKey(0)
        self._jit_inference_fn = self._load_policy(path_to_checkpoint)

        self.current_positions: np.ndarray | None = None
        self.current_velocities: np.ndarray | None = None
        self.tcp_pos: np.ndarray | None = None

        # This is the deployment equivalent of arm_ctrl in the training
        # observation and MuJoCo data.ctrl in reach.py.
        self.control: np.ndarray | None = None

        dt = 1.0 / freq_in_hz
        self.timer = self.create_timer(dt, self.inference)
        self.get_logger().info("PolicyWrapper init done.")

    def _verify_joints(
        self,
        msg: JointState,
        joint_index_by_name: dict[str, int],
    ) -> bool:
        missing_joint_names = [
            joint_name
            for joint_name in JOINT_NAMES
            if joint_name not in joint_index_by_name
        ]
        if missing_joint_names:
            self.get_logger().error(
                f"JointState message is missing required joints: {missing_joint_names}"
            )
            return False

        required_indices = [
            joint_index_by_name[joint_name] for joint_name in JOINT_NAMES
        ]
        max_required_index = max(required_indices)

        if len(msg.position) <= max_required_index:
            self.get_logger().error(
                "JointState message does not contain enough position entries for "
                f"required joints. len(position)={len(msg.position)}, "
                f"max_required_index={max_required_index}"
            )
            return False

        if len(msg.velocity) <= max_required_index:
            self.get_logger().error(
                "JointState message does not contain enough velocity entries for "
                f"required joints. len(velocity)={len(msg.velocity)}, "
                f"max_required_index={max_required_index}"
            )
            return False

        return True

    def _joint_state_callback(self, msg: JointState) -> None:
        joint_index_by_name = {name: index for index, name in enumerate(msg.name)}
        self.get_logger().info("Joint state callback")

        if not self._verify_joints(msg, joint_index_by_name):
            return

        self.current_positions = np.array(
            [
                msg.position[joint_index_by_name[joint_name]]
                for joint_name in JOINT_NAMES
            ],
            dtype=np.float32,
        )
        self.current_velocities = np.array(
            [
                msg.velocity[joint_index_by_name[joint_name]]
                for joint_name in JOINT_NAMES
            ],
            dtype=np.float32,
        )

    def _tcp_pose_callback(self, msg: PoseStamped) -> None:
        self.get_logger().info("TCp pose state callback")
        self.tcp_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float32,
        )

    def _load_policy(self, checkpoint_path: str):
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_dir():
            raise FileNotFoundError(
                f"Checkpoint path does not exist or is not a directory: {checkpoint_path}"
            )

        ppo_network_config = _load_ppo_network_config(checkpoint_path)
        network_factory_kwargs = ppo_network_config.to_dict()["network_factory_kwargs"]

        self.policy_obs_key = network_factory_kwargs.get("policy_obs_key", "state")
        self.observation_shape = _extract_observation_shape(
            ppo_network_config,
            self.policy_obs_key,
        )
        self.action_size = int(ppo_network_config.action_size)

        params = brax_checkpoint.load(checkpoint_path)

        normalizer_params = params[0]
        normalizer_mean = getattr(normalizer_params, "mean", None)
        if (
            isinstance(normalizer_mean, dict)
            and self.policy_obs_key not in normalizer_mean
        ):
            raise ValueError(
                f"Normalizer params do not contain obs key {self.policy_obs_key!r}. "
                f"Available normalizer keys: {sorted(normalizer_mean.keys())}"
            )

        # brax_checkpoint.get_network() applies running_statistics.normalize as the
        # preprocess_observations_fn when normalize_observations=True in the checkpoint.
        ppo_network = brax_checkpoint.get_network(
            ppo_network_config,
            ppo_networks.make_ppo_networks,
        )

        inference_fn = ppo_networks.make_inference_fn(ppo_network)(
            params,
            deterministic=True,
        )
        jit_inference_fn = jax.jit(inference_fn)

        dummy_obs = {
            self.policy_obs_key: jnp.zeros(self.observation_shape, dtype=jnp.float32)
        }
        dummy_action, _ = jit_inference_fn(dummy_obs, self.inference_rng_key)
        dummy_action.block_until_ready()

        if tuple(dummy_action.shape) != (self.action_size,):
            raise ValueError(
                f"Policy dummy action has shape {tuple(dummy_action.shape)}, expected "
                f"{(self.action_size,)}."
            )

        self.get_logger().info(
            "Successfully loaded policy. "
            f"checkpoint_path={checkpoint_path}, "
            f"policy_obs_key={self.policy_obs_key!r}, "
            f"observation_shape={self.observation_shape}, "
            f"action_size={self.action_size}, "
            f"normalize_observations={bool(ppo_network_config.normalize_observations)}, "
            f"dummy_action={np.asarray(jax.device_get(dummy_action), dtype=np.float32)}"
        )

        return jit_inference_fn

    def forward_pass(self, obs: np.ndarray) -> np.ndarray:
        """Run one deterministic policy forward pass and return a 6D action.

        Observation layout, 27 dims, must match _get_obs() in reach.py:

            [0 : 6]   arm_qpos       joint positions        rad
            [6 :12]   arm_qvel       joint velocities       rad/s
            [12:18]   arm_ctrl       actuator pos targets   rad
            [18:21]   tcp_pos        TCP Cartesian position m
            [21:24]   target_pos     reach target           m
            [24:27]   tcp_to_target  target_pos - tcp_pos   m
        """
        if self.observation_shape is None:
            raise RuntimeError("Policy observation shape was not initialized.")

        if tuple(obs.shape) != self.observation_shape:
            raise ValueError(
                f"Observation has shape {tuple(obs.shape)}, expected "
                f"{self.observation_shape}."
            )

        obs_jax = jnp.asarray(obs, dtype=jnp.float32)
        action, _ = self._jit_inference_fn(
            {self.policy_obs_key: obs_jax},
            self.inference_rng_key,
        )

        clipped_action = jnp.clip(action, -1.0, 1.0)
        return np.asarray(jax.device_get(clipped_action), dtype=np.float32)

    def inference(self) -> None:
        if (
            self.current_positions is None
            or self.current_velocities is None
            or self.tcp_pos is None
        ):
            self.get_logger().info(
                "current position, current velocity or tcp pos is None, skipping this iteration.",
                throttle_duration_sec=0.1,
            )
            return

        if self.control is None:
            # The first deployment arm_ctrl should be a sensible position target.
            self.control = self.current_positions.copy()

        tcp_to_target = TARGET_POS_IN_M - self.tcp_pos

        obs = np.concatenate(
            [
                self.current_positions,  # 6  arm_qpos
                self.current_velocities,  # 6  arm_qvel
                self.control,  # 6  arm_ctrl
                self.tcp_pos,  # 3  tcp_pos
                TARGET_POS_IN_M,  # 3  target_pos
                tcp_to_target,  # 3  tcp_to_target
            ],
            dtype=np.float32,
        )

        delta = self.forward_pass(obs)
        self.get_logger().info("Forward pass done")

        # Mirrors the RobcoReach environment step logic:
        # arm_ctrl = clip(arm_ctrl_prev + action * action_scale)
        unclipped_control = self.control + delta * ACTION_SCALE
        self.control = np.clip(
            unclipped_control,
            -JOINT_LIMIT_IN_RAD,
            JOINT_LIMIT_IN_RAD,
        ).astype(np.float32)

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(value) for value in self.control]
        self.action_publisher.publish(msg)

        self.get_logger().info(f"Published msg={msg}", throttle_duration_sec=1.0)


def main(args=None) -> None:
    rclpy.init(args=args)

    package_share_dir = get_package_share_directory("policy_deployment")
    path_to_checkpoint = Path(package_share_dir) / "policy_models" / CHECKPOINT_DIR_NAME

    node = PolicyWrapper(
        joint_state_topic=JOINT_STATE_TOPIC,
        tcp_pose_topic=TCP_POSE_TOPIC,
        action_topic=ACTION_TOPIC,
        path_to_checkpoint=path_to_checkpoint,
        freq_in_hz=FREQ_IN_HZ,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
