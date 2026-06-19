#!/usr/bin/env python3
import json
import os

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
import rclpy
from ament_index_python.packages import get_package_share_directory
from brax.training.agents.ppo import networks as ppo_networks
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

JOINT_STATE_TOPIC = "/joint_states"
TCP_POSE_TOPIC = "/current_pose"
ACTION_TOPIC = "/target_joint"
CHECKPOINT_DIR_NAME = "000062259200"
FREQ_IN_HZ = 100.0

JOINT_LIMIT_IN_RAD = 4.7124
ACTION_SCALE = 0.02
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
        with open(config_path, "r") as f:
            net_config = json.load(f)

        obs_size = net_config["observation_size"]["state"]["shape"][0]
        action_size = net_config["action_size"]
        layer_list = net_config["network_factory_kwargs"]["policy_hidden_layer_sizes"]
        policy_hidden_layer_sizes = tuple(layer_list)

        network_factory = ppo_networks.make_ppo_networks(
            observation_size=obs_size,
            action_size=action_size,
            policy_hidden_layer_sizes=policy_hidden_layer_sizes,
        )

        try:
            checkpointer = ocp.StandardCheckpointer()
            restored_state = checkpointer.restore(checkpoint_path)
            if "params" in restored_state:
                params = restored_state["params"]
            elif (
                "normalizer" in restored_state
                and "params" in restored_state["normalizer"]
            ):
                params = restored_state["normalizer"]["params"]
            else:
                params = restored_state
        except Exception:
            self.get_logger().error("Unable to load policy checkpoint.")
            raise
        self.get_logger().info("Successfully loaded policy.")

        inference_fn = ppo_networks.make_inference_fn(network_factory)(
            params, deterministic=True
        )
        return jax.jit(inference_fn)

    def forward_pass(self, obs: jnp.ndarray) -> jnp.ndarray:
        """Run one policy forward pass and return a 6D delta action in [-1, 1].

        Observation layout — 27 dims, must match _get_obs() in reach.py:
            [0 : 6]   arm_qpos      joint positions        (rad)
            [6 :12]   arm_qvel      joint velocities       (rad/s)
            [12:18]   arm_ctrl      actuator pos targets   (rad)
            [18:21]   tcp_pos       TCP Cartesian position (m)
            [21:24]   target_pos    reach target           (m)
            [24:27]   tcp_to_target target_pos − tcp_pos   (m)
        """
        action, _ = self._jit_inference_fn(obs, jax.random.PRNGKey(0))
        return action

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

        # Integrate delta into position targets — mirrors step() in reach.py:
        #   arm_ctrl = clip(arm_ctrl_prev + executed_action * action_scale)
        # NOTE: add explicit joint-limit clipping here once limits are confirmed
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
