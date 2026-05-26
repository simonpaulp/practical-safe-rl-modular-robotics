from .joint_state import JointStatePublisher
from .joint_trajectory import JointTrajectoryPublisher

PUBLISHER_REGISTRY: dict = {
    "joint_state": JointStatePublisher,
    "joint_trajectory": JointTrajectoryPublisher,
}
