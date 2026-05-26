from rclpy.node import Node
from sensor_msgs.msg import JointState

from .signal_publisher import SignalPublisher


class JointStatePublisher(SignalPublisher):
    """Publisher for the JointState topic"""

    def __init__(
        self,
        node: Node,
        topic: str,
        joint_names: list[str],
        target_joint_index: int,
        **_,  # absorb additional arguments
    ) -> None:
        if target_joint_index >= len(joint_names):
            raise ValueError(
                f"joint_index {target_joint_index} out of range "
                f"for joint_names of length {len(joint_names)}"
            )
        self._node = node
        self._joint_names = joint_names
        self._target_joint_index = target_joint_index
        self._pub = node.create_publisher(JointState, topic, 10)

    def publish(self, value: float, stamp) -> None:
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = self._joint_names
        positions = [0.0] * len(self._joint_names)

        positions[self._target_joint_index] = value
        msg.position = positions
        self._pub.publish(msg)
