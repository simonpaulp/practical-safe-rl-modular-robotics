from abc import ABC, abstractmethod


class SignalProfile(ABC):
    """Abstract signal profile class for classes that map time to
    a scalar output
    """

    @abstractmethod
    def sample(self, t: float) -> float:
        """signal value at a specific time t in seconds"""
        pass

    @property
    @abstractmethod
    def total_duration(self) -> float:
        """total duration of the profile in seconds"""
        pass
