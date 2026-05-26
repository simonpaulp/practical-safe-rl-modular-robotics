from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from .signal_publisher import SignalPublisher


class JointTrajectoryPublisher(SignalPublisher):
    """Streaming based publisher for the JointTrajectory topic which
    instructs the JointTrajectoryController to reach the desired point within
    the next tick"""

    def __init__(
        self,
        node: Node,
        topic: str,
        joint_names: list[str],
        target_joint_index: int,
        publish_rate_in_hz: float,
    ) -> None:
        if target_joint_index >= len(joint_names):
            raise ValueError(
                f"joint_index {target_joint_index} out of range "
                f"for joint_names of length {len(joint_names)}"
            )
        self._node = node
        self._joint_names = joint_names
        self._target_joint_index = target_joint_index
        self._pub = node.create_publisher(JointTrajectory, topic, 10)

        # pre-compute fixed time_from_start for every point
        period_ns = int(1e9 / publish_rate_in_hz)
        self._time_from_start = Duration(
            sec=period_ns // 1_000_000_000,
            nanosec=period_ns % 1_000_000_000,
        )

    def publish(self, value: float, stamp) -> None:
        msg = JointTrajectory()
        msg.header.stamp = stamp
        msg.joint_names = self._joint_names

        point = JointTrajectoryPoint()
        positions = [0.0] * len(self._joint_names)
        positions[self._target_joint_index] = value
        point.positions = positions
        point.time_from_start = self._time_from_start

        msg.points = [point]
        self._pub.publish(msg)
