#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import jax
import jax.numpy as jnp
import os
import json
import orbax.checkpoint as ocp


class PolicyWrapper(Node):
    def __init__(
        self, env_topic: str, action_topic: str, path_to_policy: str, freq_in_hz: float
    ):
        super().__init__("policy_wrapper")

        # 1. Define paths so they are available for parameter defaults
        current_dir = os.path.dirname(os.path.abspath(__file__))

        # 2. Declare Parameters
        self.declare_parameter("action_topic", "/target_joint")
        self.declare_parameter("env_topic", "/joint_states")
        self.declare_parameter("freq_in_hz", 20.0)
        self.declare_parameter("checkpoint_name", "000062259200")

        # 3. Extraction
        env_topic = (
            self.get_parameter("env_topic").get_parameter_value().string_value
        )
        action_topic = (
            self.get_parameter("action_topic")
            .get_parameter_value()
            .string_value
        )
        freq_in_hz = (
            self.get_parameter("freq_in_hz").get_parameter_value().double_value
        )
        ckpt_name = (
            self.get_parameter("checkpoint_name")
            .get_parameter_value()
            .string_value
        )

        # 4. Construct Absolute Paths dynamically using the checkpoint name
        self.ckpt_dir = os.path.abspath(
            os.path.join(current_dir, "policy_models", ckpt_name)
        )
        self.config_path = os.path.join(self.ckpt_dir, "ppo_network_config.json")

        # 5. Verify Files Exist
        if not os.path.exists(self.config_path):
            self.get_logger().error(f"Config file missing inside checkpoint folder: {self.config_path}")
            raise FileNotFoundError(f"Missing: {self.config_path}")

        # 3. Create Ros Interfaces
        self.create_subscription(JointState, env_topic, self._joint_state_callback, 10)
        self.action_publisher = self.create_publisher(
            Float64MultiArray, action_topic, 10
        )

        # 4 Initialize policy
        self._policy_params, self._jit_inference_fn = self._load_policy(
            self.ckpt_dir, self.config_path
        )

        self.current_positions = None
        self.current_velocities = None

        dt = 1 / freq_in_hz
        self.timer = self.create_timer(dt, self.inference)






        self._policy = self._load_policy(path_to_policy)

        # wrap policy for just-in-time compilation which improves latency
        self._jit_policy = jax.jit(self.forward_pass)

        self.current_positions = None
        self.current_velocities = None

        dt = 1 / freq_in_hz
        self.timer = self.create_timer(dt, self.inference)

    
    def _load_policy(self, ckpt_path: str, config_path: str):
        import json
        import orbax.checkpoint as ocp
        from brax.training.agents.ppo import networks as ppo_networks

        if not os.path.exists(config_path):
            self.get_logger().error(f"Config file not found: {config_path}")
            raise FileNotFoundError(f"Missing config at {config_path}")

        # 1. Parse your architecture details from the JSON configuration
        self.get_logger().info(f"Loading config from: {config_path}")
        with open(config_path, "r") as f:
            net_config = json.load(f)

        # Map nested structure for observation size: ["observation_size"]["state"]["shape"][0] -> 27
        obs_size = net_config["observation_size"]["state"]["shape"][0]
        action_size = net_config["action_size"]

        # Parse and sort the hidden layers dict {"0": 256, "1": 256...} into a clean tuple (256, 256, 256)
        layer_dict = net_config["policy_hidden_layer_sizes"]
        policy_hidden_layer_sizes = tuple(layer_dict[str(i)] for i in range(len(layer_dict)))

        # 2. Rebuild the exact Brax PPO actor-critic network structure
        network_factory = ppo_networks.make_ppo_networks(
            observation_size=obs_size,
            action_size=action_size,
            policy_hidden_layer_sizes=policy_hidden_layer_sizes,
        )

        # 3. Restore weights from the Orbax database
        self.get_logger().info(f"Restoring weights from: {ckpt_path}")
        checkpointer = ocp.StandardCheckpointer()
        restored_state = checkpointer.restore(ckpt_path)

        # Handle structure variations inside the restored dict
        if "params" in restored_state:
            params = restored_state["params"]
        elif "normalizer" in restored_state and "params" in restored_state["normalizer"]:
            params = restored_state["normalizer"]["params"]
        else:
            params = restored_state

        # 4. Generate the executable policy inference function and JIT compile it
        inference_fn = ppo_networks.make_inference_fn(network_factory)(params)
        jit_inference_fn = jax.jit(inference_fn)

        return params, jit_inference_fn

    def _joint_state_callback(self, msg: JointState):
        self.current_positions = jnp.array(msg.position)
        self.current_velocities = jnp.array(msg.velocity)

    def inference(self):
        # Gate: Block execution until the first JointState message updates our states
        if self.current_positions is None or self.current_velocities is None:
            return

        # Combine positions and velocities to form the current environment state observation
        env_obs = jnp.concatenate([self.current_positions, self.current_velocities])

        # Execute internal forward pass (deterministic via constant PRNGKey)
        # Brax returns: (action, extra_policy_states)
        action_jax, _ = self._jit_inference_fn(env_obs, jax.random.PRNGKey(0))

        # Log output safely to stdout to ensure things run correctly
        self.get_logger().info(f"Dry-run forward pass action output: {action_jax}")

        # --- BLOCKED PUBLISHING STEP FOR TESTING ---
        # joint_deltas = action_jax
        # target_positions = (self.current_positions + joint_deltas).tolist()
        # message = Float64MultiArray()
        # message.data = target_positions
        # self.action_publisher.publish(message)




def main(args=None):
    rclpy.init(args=args)
    # The signature in your draft accepts arguments but we default-initialize via ROS2 parameters
    node = PolicyWrapper(
        env_topic="/joint_states",
        action_topic="/target_joint",
        path_to_policy="",  # Handled natively by ROS2 params inside __init__ now
        freq_in_hz=20.0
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
