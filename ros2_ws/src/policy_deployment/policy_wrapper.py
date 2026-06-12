#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import jax
import jax.numpy as jnp
import pickle

ACTION_TOPIC = "/target_joint"


class PolicyWrapper(Node):
    def __init__(
        self, env_topic: str, action_topic: str, path_to_policy: str, freq_in_hz: float
    ):
        super().__init__("policy_wrapper")

        self.create_subscription(JointState, env_topic, self._joint_state_callback, 10)
        self.action_publisher = self.create_publisher(
            Float64MultiArray, action_topic, 10
        )

        self._policy = self._load_policy(path_to_policy)

        # wrap policy for just-in-time compilation which improves latency
        self._jit_policy = jax.jit(self.forward_pass)

        self.current_positions = None
        self.current_velocities = None

        dt = 1 / freq_in_hz
        self.timer = self.create_timer(dt, self.inference)

    def _joint_state_callback(self, msg: JointState):
        self.current_positions = jnp.array(msg.position)
        self.current_velocities = jnp.array(msg.velocity)

    def _load_policy(self, path: str):
        with open(path, "rb") as f:
            return pickle.load(f)

    def forward_pass(self, params, obs):
        # TODO find out how to do forward pass
        pass

    def inference(self):
        if self.current_positions is not None and self.current_velocities is not None:
            return

        # TODO find out how environment vector looks like exactly
        env = jnp.concatenate([self.current_positions, self.current_velocities])

        # forward pass
        joint_deltas = self._jit_policy(self._policy, env)

        target_positions = (self.current_positions + joint_deltas).tolist()

        message = Float64MultiArray()
        message.data = target_positions
        self.action_publisher.publish(message)


def main(args=None):
    rclpy.init()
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
