from .signal_profile import SignalProfile


class StepProfile(SignalProfile):
    """Step function profile that travels back to zero"""

    def __init__(
        self,
        amplitude_in_deg: float,
        amplitude_duration_in_s: float,
        start_and_end_delay_in_s: float,
    ) -> None:
        self._amplitude_in_deg = amplitude_in_deg
        self._amplitude_duration_in_s = amplitude_duration_in_s
        self._delay_in_s = start_and_end_delay_in_s

    def sample(self, t: float) -> float:
        start = self._delay_in_s
        end = self._delay_in_s + self._amplitude_duration_in_s
        value = 0.0
        if start <= t < end:
            value = self._amplitude_in_deg

        return value

    @property
    def total_duration(self) -> float:
        duration = 2 * self._delay_in_s + self._amplitude_duration_in_s
        return duration
