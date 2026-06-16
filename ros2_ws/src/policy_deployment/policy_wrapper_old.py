#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped, Point
import jax
import jax.numpy as jnp
import os
import json
import orbax.checkpoint as ocp

JOINT_NAMES = [
    "joint0_joint",
    "joint1_joint",
    "joint2_joint",
    "joint3_joint",
    "joint4_joint",
    "joint5_joint",
]


class PolicyWrapper(Node):
    def __init__(self):
        super().__init__("policy_wrapper")

        current_dir = os.path.dirname(os.path.abspath(__file__))

        # Declare Overridable ROS2 Parameters
        self.declare_parameter("action_topic", "/target_joint")
        self.declare_parameter("env_topic", "/joint_states")
        self.declare_parameter("pose_topic", "/current_pose")
        self.declare_parameter("freq_in_hz", 100.0)
        self.declare_parameter("checkpoint_name", "000062259200")

        env_topic = self.get_parameter("env_topic").get_parameter_value().string_value
        action_topic = (
            self.get_parameter("action_topic").get_parameter_value().string_value
        )
        pose_topic = self.get_parameter("pose_topic").get_parameter_value().string_value
        freq_in_hz = self.get_parameter("freq_in_hz").get_parameter_value().double_value
        ckpt_name = (
            self.get_parameter("checkpoint_name").get_parameter_value().string_value
        )

        self.ckpt_dir = os.path.abspath(
            os.path.join(current_dir, "policy_models", ckpt_name)
        )
        self.config_path = os.path.join(self.ckpt_dir, "ppo_network_config.json")

        # Auto-fallback framework
        if not os.path.exists(self.ckpt_dir):
            os.makedirs(self.ckpt_dir, exist_ok=True)
            self.get_logger().info(f"Creating missing model path at: {self.ckpt_dir}")
            if not os.path.exists(self.config_path):
                with open(self.config_path, "w") as f:
                    json.dump(
                        {
                            "observation_size": {"state": {"shape": [27]}},
                            "action_size": 6,
                            "network_factory_kwargs": {
                                "policy_hidden_layer_sizes": [256, 256]
                            },
                        },
                        f,
                    )

        # Policy State Management
        self.current_positions = None
        self.current_velocities = None
        self.last_action = jnp.zeros(6)
        self.tcp_pos = None
        self.target_pos = None

        # Track integrated joint targets locally
        self.integrated_arm_ctrl = None

        # ROS Interfaces
        self.create_subscription(JointState, env_topic, self._joint_state_callback, 10)
        self.create_subscription(PoseStamped, pose_topic, self._pose_callback, 10)

        self.target_subscriber = self.create_subscription(
            Point, "set_target_position", self._set_target_callback, 10
        )

        # Updated to JointState message type
        self.action_publisher = self.create_publisher(JointState, action_topic, 10)

        # Initialize policy
        self._policy_params, self._jit_inference_fn = self._load_policy(
            self.ckpt_dir, self.config_path
        )

        dt = 1 / freq_in_hz
        self.timer = self.create_timer(dt, self.inference)

    def _load_policy(self, ckpt_path: str, config_path: str):
        from brax.training.agents.ppo import networks as ppo_networks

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
            restored_state = checkpointer.restore(ckpt_path)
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
            self.get_logger().warn(
                "No checkpoint weights found. Defaulting to random initialization."
            )
            params = network_factory.init(jax.random.PRNGKey(0))

        inference_fn = ppo_networks.make_inference_fn(network_factory)(params)
        jit_inference_fn = jax.jit(inference_fn)

        return params, jit_inference_fn

    def _joint_state_callback(self, msg: JointState):
        self.current_positions = jnp.array(msg.position)
        self.current_velocities = jnp.array(msg.velocity)

    def _pose_callback(self, msg: PoseStamped):
        self.tcp_pos = jnp.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
        )

    def _set_target_callback(self, msg: Point):
        self.target_pos = jnp.array([msg.x, msg.y, msg.z])
        self.get_logger().info(f"New target position registered: {self.target_pos}")

    def inference(self):
        if (
            self.current_positions is None
            or self.current_velocities is None
            or self.target_pos is None
            or self.tcp_pos is None
        ):
            return

        # Initialize the integrated tracking state to current robot positions on startup
        if self.integrated_arm_ctrl is None:
            self.integrated_arm_ctrl = self.current_positions

        tcp_to_target = self.target_pos - self.tcp_pos

        env_obs = jnp.concatenate(
            [
                self.current_positions,
                self.current_velocities,
                self.last_action,
                self.tcp_pos,
                self.target_pos,
                tcp_to_target,
            ]
        )

        action_jax, _ = self._jit_inference_fn(env_obs, jax.random.PRNGKey(0))
        self.get_logger().info(f"Forward pass action output: {action_jax}")
        self.last_action = action_jax

        # Accumulate the delta commands using the training scale factor (0.02)
        action_scale = 0.002  # was 0.02 before
        self.integrated_arm_ctrl = self.integrated_arm_ctrl + (
            action_jax * action_scale
        )

        # Publish JointState instead of Float64MultiArray
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = self.integrated_arm_ctrl.tolist()

        self.action_publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PolicyWrapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
