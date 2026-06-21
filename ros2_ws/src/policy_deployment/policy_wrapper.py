#!/usr/bin/env python3

import json
import os
from typing import Any

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
import rclpy
from ament_index_python.packages import get_package_share_directory
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

JOINT_STATE_TOPIC = "/joint_states"
TCP_POSE_TOPIC = "/current_pose"
ACTION_TOPIC = "/target_joint"
CHECKPOINT_DIR_NAME = "RobcoReach-20260621-092633-step-000062259200"
FREQ_IN_HZ = 100.0

JOINT_LIMIT_IN_RAD = 4.7124
ACTION_SCALE = 0.02
OBS_SIZE = 27
ACTION_SIZE = 6

JOINT_NAMES = [
    "joint0_joint",
    "joint1_joint",
    "joint2_joint",
    "joint3_joint",
    "joint4_joint",
    "joint5_joint",
]

# TODO add RL training bounds
TARGET_POS_IN_M = jnp.array([0.35, -0.28, 0.7], dtype=jnp.float32)


def _resolve_activation(activation: Any) -> Any:
    if activation is None or not isinstance(activation, str):
        return activation

    if activation == "silu":
        return jax.nn.silu
    if activation == "swish":
        return jax.nn.swish
    if activation == "relu":
        return jax.nn.relu
    if activation == "tanh":
        return jnp.tanh
    if activation == "elu":
        return jax.nn.elu

    raise ValueError(f"Unsupported activation in ppo_network_config.json: {activation}")


def _resolve_kernel_initializer_factory(initializer_name: Any) -> Any:
    """Resolve serialized initializer names to initializer factories.

    Brax make_ppo_networks expects the factory, not the initialized init
    function. For example, it expects jax.nn.initializers.lecun_uniform,
    not jax.nn.initializers.lecun_uniform().
    """
    if initializer_name is None or not isinstance(initializer_name, str):
        return initializer_name

    if initializer_name == "lecun_uniform":
        return jax.nn.initializers.lecun_uniform
    if initializer_name == "lecun_normal":
        return jax.nn.initializers.lecun_normal
    if initializer_name in ("glorot_uniform", "xavier_uniform"):
        return jax.nn.initializers.glorot_uniform
    if initializer_name in ("glorot_normal", "xavier_normal"):
        return jax.nn.initializers.glorot_normal
    if initializer_name == "orthogonal":
        return jax.nn.initializers.orthogonal

    raise ValueError(
        f"Unsupported kernel initializer in ppo_network_config.json: {initializer_name}"
    )


def _prepare_network_factory_kwargs(
    network_factory_kwargs: dict[str, Any],
) -> dict[str, Any]:
    network_factory_kwargs = dict(network_factory_kwargs)

    network_factory_kwargs["policy_hidden_layer_sizes"] = tuple(
        network_factory_kwargs["policy_hidden_layer_sizes"]
    )
    network_factory_kwargs["value_hidden_layer_sizes"] = tuple(
        network_factory_kwargs["value_hidden_layer_sizes"]
    )

    network_factory_kwargs["activation"] = _resolve_activation(
        network_factory_kwargs.get("activation")
    )

    network_factory_kwargs["policy_network_kernel_init_fn"] = (
        _resolve_kernel_initializer_factory(
            network_factory_kwargs.get("policy_network_kernel_init_fn")
        )
    )
    network_factory_kwargs["value_network_kernel_init_fn"] = (
        _resolve_kernel_initializer_factory(
            network_factory_kwargs.get("value_network_kernel_init_fn")
        )
    )
    network_factory_kwargs["mean_kernel_init_fn"] = _resolve_kernel_initializer_factory(
        network_factory_kwargs.get("mean_kernel_init_fn")
    )

    return network_factory_kwargs


def _restore_running_statistics_state(normalizer_params: Any) -> Any:
    """Convert Orbax's dict restore back into Brax's normalizer state object."""
    if not isinstance(normalizer_params, dict):
        return normalizer_params

    required_keys = ("count", "mean", "summed_variance", "std", "std_eps")
    missing_keys = [key for key in required_keys if key not in normalizer_params]
    if missing_keys:
        raise ValueError(
            f"Normalizer params are missing required keys: {missing_keys}. "
            f"Available keys: {normalizer_params.keys()}"
        )

    return running_statistics.RunningStatisticsState(
        count=normalizer_params["count"],
        mean=normalizer_params["mean"],
        summed_variance=normalizer_params["summed_variance"],
        std=normalizer_params["std"],
        std_eps=normalizer_params["std_eps"],
    )


def _restore_checkpoint_params(checkpoint_path: str) -> list[Any]:
    checkpointer = ocp.StandardCheckpointer()
    restored_state = checkpointer.restore(checkpoint_path)

    if not isinstance(restored_state, list) or len(restored_state) != 3:
        raise ValueError(
            "Expected checkpoint to restore as "
            "[normalizer_params, policy_params, value_params], "
            f"but got {type(restored_state)}."
        )

    normalizer_params = _restore_running_statistics_state(restored_state[0])
    return [normalizer_params, restored_state[1], restored_state[2]]


class PolicyWrapper(Node):
    def __init__(
        self,
        joint_state_topic: str,
        tcp_pose_topic: str,
        action_topic: str,
        path_to_checkpoint: str,
        path_to_config: str,
        freq_in_hz: float,
    ):
        super().__init__("policy_wrapper")
        self.create_subscription(
            JointState, joint_state_topic, self._joint_state_callback, 10
        )
        self.create_subscription(
            PoseStamped, tcp_pose_topic, self._tcp_pose_callback, 10
        )
        self.action_publisher = self.create_publisher(JointState, action_topic, 10)

        self.policy_obs_key = "state"
        self.inference_rng_key = jax.random.PRNGKey(0)
        self._jit_inference_fn = self._load_policy(path_to_checkpoint, path_to_config)

        self.current_positions = None
        self.current_velocities = None
        self.tcp_pos = None

        self.control: jnp.ndarray | None = None

        dt = 1.0 / freq_in_hz
        self.timer = self.create_timer(dt, self.inference)

    def _joint_state_callback(self, msg: JointState) -> None:
        index_by_name = {name: index for index, name in enumerate(msg.name)}

        missing_joint_names = [
            joint_name for joint_name in JOINT_NAMES if joint_name not in index_by_name
        ]
        if missing_joint_names:
            self.get_logger().error(
                f"JointState message is missing required joints: {missing_joint_names}"
            )
            return

        positions = [
            msg.position[index_by_name[joint_name]] for joint_name in JOINT_NAMES
        ]

        velocities = [
            msg.velocity[index_by_name[joint_name]] for joint_name in JOINT_NAMES
        ]

        self.current_positions = jnp.array(positions, dtype=jnp.float32)
        self.current_velocities = jnp.array(velocities, dtype=jnp.float32)

    def _tcp_pose_callback(self, msg: PoseStamped) -> None:
        self.tcp_pos = jnp.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=jnp.float32,
        )

    def _load_policy(self, checkpoint_path: str, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            net_config = json.load(f)

        action_size = int(net_config["action_size"])
        if action_size != ACTION_SIZE:
            raise ValueError(
                f"Checkpoint action size is {action_size}, expected {ACTION_SIZE}."
            )

        observation_size_config = net_config["observation_size"]
        network_factory_kwargs = _prepare_network_factory_kwargs(
            net_config["network_factory_kwargs"]
        )

        self.policy_obs_key = network_factory_kwargs.get("policy_obs_key", "state")

        if self.policy_obs_key not in observation_size_config:
            raise ValueError(
                f"Policy obs key {self.policy_obs_key!r} not found in "
                f"observation_size config."
            )

        obs_shape = observation_size_config[self.policy_obs_key]["shape"]
        if list(obs_shape) != [OBS_SIZE]:
            raise ValueError(
                f"Checkpoint observation shape for {self.policy_obs_key!r} is "
                f"{obs_shape}, expected [{OBS_SIZE}]."
            )

        restored_state = _restore_checkpoint_params(checkpoint_path)

        normalizer_params = restored_state[0]
        if self.policy_obs_key not in normalizer_params.mean:
            raise ValueError(
                f"Normalizer params do not contain obs key {self.policy_obs_key!r}."
            )

        network_factory = ppo_networks.make_ppo_networks(
            observation_size={self.policy_obs_key: (OBS_SIZE,)},
            action_size=action_size,
            **network_factory_kwargs,
        )

        inference_fn = ppo_networks.make_inference_fn(network_factory)(
            restored_state,
            deterministic=True,
        )
        jit_inference_fn = jax.jit(inference_fn)

        # JIT once outside control loop
        dummy_obs = {self.policy_obs_key: jnp.zeros((OBS_SIZE,), dtype=jnp.float32)}
        dummy_action, _ = jit_inference_fn(dummy_obs, self.inference_rng_key)
        dummy_action.block_until_ready()

        self.get_logger().info(
            "Successfully loaded policy with observation normalization. "
            f"policy_obs_key={self.policy_obs_key!r}, "
            f"dummy_action={dummy_action}"
        )

        return jit_inference_fn

    def forward_pass(self, obs: jnp.ndarray) -> jnp.ndarray:
        """Run one policy forward pass and return a 6D delta action in [-1, 1].

        Observation layout — 27 dims, must match _get_obs() in reach.py:
            [0 : 6]   arm_qpos      joint positions        (rad)
            [6 :12]   arm_qvel      joint velocities       (rad/s)
            [12:18]   arm_ctrl      actuator pos targets   (rad)
            [18:21]   tcp_pos       TCP Cartesian position (m)
            [21:24]   target_pos    reach target           (m)
            [24:27]   tcp_to_target target_pos - tcp_pos   (m)
        """
        action, _ = self._jit_inference_fn(
            {self.policy_obs_key: obs},
            self.inference_rng_key,
        )
        return jnp.clip(action, -1.0, 1.0)

    def inference(self) -> None:
        if (
            self.current_positions is None
            or self.current_velocities is None
            or self.tcp_pos is None
        ):
            return

        if self.control is None:
            self.control = self.current_positions

        tcp_to_target = TARGET_POS_IN_M - self.tcp_pos

        obs = jnp.concatenate(
            [
                self.current_positions,  # 6  arm_qpos
                self.current_velocities,  # 6  arm_qvel
                self.control,  # 6  arm_ctrl  (position targets, NOT IDs)
                self.tcp_pos,  # 3  tcp_pos
                TARGET_POS_IN_M,  # 3  target_pos
                tcp_to_target,  # 3  tcp_to_target
            ]
        )  # shape: (27,)

        delta = self.forward_pass(obs)  # shape: (6,), values in [-1, 1]

        # Integrate delta into position targets, mirroring step() in reach.py:
        #   arm_ctrl = clip(arm_ctrl_prev + executed_action * action_scale)
        unclipped_control = self.control + delta * ACTION_SCALE
        self.control = jnp.clip(
            unclipped_control, -JOINT_LIMIT_IN_RAD, JOINT_LIMIT_IN_RAD
        )

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = self.control.tolist()
        self.action_publisher.publish(msg)


def main(args=None):
    rclpy.init()
    package_share_dir = get_package_share_directory("policy_deployment")
    path_to_checkpoint = os.path.join(
        package_share_dir, "policy_models", CHECKPOINT_DIR_NAME
    )
    path_to_config = os.path.join(path_to_checkpoint, "ppo_network_config.json")

    node = PolicyWrapper(
        JOINT_STATE_TOPIC,
        TCP_POSE_TOPIC,
        ACTION_TOPIC,
        path_to_checkpoint,
        path_to_config,
        FREQ_IN_HZ,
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
