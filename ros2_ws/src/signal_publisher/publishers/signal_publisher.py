from abc import ABC, abstractmethod


class SignalPublisher(ABC):
    """Abstract signal publisher class that publishes values to a ROS2 topic"""

    @abstractmethod
    def publish(self, value: float, stamp) -> None:
        """packs value into target message type and publishes it"""
        pass
