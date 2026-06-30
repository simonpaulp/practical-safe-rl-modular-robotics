#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

from policy_deployment.policy_loader import BraxPpoPolicy

JOINT_STATE_TOPIC = "/joint_states"
TCP_POSE_TOPIC = "/current_pose"
TARGET_POSE_TOPIC = "/target_pose"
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


class PolicyWrapper(Node):
    def __init__(
        self,
        joint_state_topic: str,
        tcp_pose_topic: str,
        target_pose_topic: str,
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
        self.create_subscription(
            PoseStamped,
            target_pose_topic,
            self._target_pose_callback,
            qos_profile_sensor_data,
        )
        self.action_publisher = self.create_publisher(JointState, action_topic, 10)

        self.policy = BraxPpoPolicy(
            path_to_checkpoint,
            log_info=self.get_logger().info,
        )

        self.current_positions: np.ndarray | None = None
        self.current_velocities: np.ndarray | None = None
        self.tcp_pos: np.ndarray | None = None
        self.target_pos: np.ndarray | None = None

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
        self.tcp_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float32,
        )

    def _target_pose_callback(self, msg: PoseStamped) -> None:
        self.target_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float32,
        )

    def _build_observation(self) -> np.ndarray:
        """Build the 27D deployment observation.

        Observation layout, 27 dims, must match _get_obs() in reach.py:

            [0 : 6]   arm_qpos       joint positions        rad
            [6 :12]   arm_qvel       joint velocities       rad/s
            [12:18]   arm_ctrl       actuator pos targets   rad
            [18:21]   tcp_pos        TCP Cartesian position m
            [21:24]   target_pos     reach target           m
            [24:27]   tcp_to_target  target_pos - tcp_pos   m
        """
        if self.current_positions is None:
            raise RuntimeError(
                "Cannot build observation because current_positions is None."
            )

        if self.current_velocities is None:
            raise RuntimeError(
                "Cannot build observation because current_velocities is None."
            )

        if self.tcp_pos is None:
            raise RuntimeError("Cannot build observation because tcp_pos is None.")

        if self.target_pos is None:
            raise RuntimeError("Cannot build observation because target_pos is None.")

        if self.control is None:
            raise RuntimeError("Cannot build observation because control is None.")

        tcp_to_target = self.target_pos - self.tcp_pos

        return np.concatenate(
            [
                self.current_positions,  # 6  arm_qpos
                self.current_velocities,  # 6  arm_qvel
                self.control,  # 6  arm_ctrl
                self.tcp_pos,  # 3  tcp_pos
                self.target_pos,  # 3  target_pos
                tcp_to_target,  # 3  tcp_to_target
            ],
            dtype=np.float32,
        )

    def inference(self) -> None:
        if (
            self.current_positions is None
            or self.current_velocities is None
            or self.tcp_pos is None
            or self.target_pos is None
        ):
            self.get_logger().info(
                "current position, current velocity, tcp pos or target pos is None, "
                "skipping this iteration.",
                throttle_duration_sec=0.1,
            )
            return

        if self.control is None:
            # The first deployment arm_ctrl should be a sensible position target.
            # This is intentionally initialized only after the first target pose
            # has been received, so the policy does not publish movement commands
            # before a target exists.
            self.control = self.current_positions.copy()

        obs = self._build_observation()
        delta = self.policy.forward_pass(obs)

        if tuple(delta.shape) != (NUM_ARM_JOINTS,):
            raise ValueError(
                f"Policy returned action with shape {tuple(delta.shape)}, expected "
                f"{(NUM_ARM_JOINTS,)}."
            )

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
        target_pose_topic=TARGET_POSE_TOPIC,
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
