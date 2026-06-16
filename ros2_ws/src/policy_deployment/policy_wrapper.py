#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
import jax
import jax.numpy as jnp
import json
from brax.training.agents.ppo import networks as ppo_networks
import orbax.checkpoint as ocp

JOINT_STATE_TOPIC = "/joint_states"
TCP_POSE_TOPIC = "/current_pose"
ACTION_TOPIC = "/target_joint"
PATH_TO_CHECKPOINT = "policy_models/000062259200"
PATH_TO_CONFIG = "policy_models/000062259200/ppo_network_config.json"
FREQ_IN_HZ = 100.0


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
        self.create_subscription(
            JointState, joint_state_topic, self._joint_state_callback, 10
        )

        self.action_publisher = self.create_publisher(JointState, action_topic, 10)

        self._policy = self._load_policy(path_to_checkpoint, path_to_config)

        # wrap policy for just-in-time compilation which improves latency
        self._jit_policy = jax.jit(self.forward_pass)

        self.current_positions = None
        self.current_velocities = None
        self.tcp_pos = None

        dt = 1 / freq_in_hz
        self.timer = self.create_timer(dt, self.inference)

    def _joint_state_callback(self, msg: JointState):
        self.current_positions = jnp.array(msg.position)
        self.current_velocities = jnp.array(msg.velocity)

    def _tcp_pose_callback(self, msg: PoseStamped):
        self.tcp_pos = jnp.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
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

        inference_fn = ppo_networks.make_inference_fn(network_factory)(params)
        jit_inference_fn = jax.jit(inference_fn)

        return params, jit_inference_fn

    def forward_pass(self, params, obs):
        # TODO find out how to do forward pass
        pass

    def inference(self):
        # TODO find out how to do inference
        pass


def main(args=None):
    rclpy.init()
    node = PolicyWrapper(
        JOINT_STATE_TOPIC,
        TCP_POSE_TOPIC,
        ACTION_TOPIC,
        PATH_TO_CHECKPOINT,
        PATH_TO_CONFIG,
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
