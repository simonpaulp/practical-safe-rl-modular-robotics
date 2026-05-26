import math
from .signal_profile import SignalProfile


class SineProfile(SignalProfile):
    """Sine wave profile centered around zero"""

    def __init__(
        self,
        amplitude_in_deg: float,
        frequency_in_hz: float,
        num_full_periods: int,
        start_and_end_delay_in_s: float,
    ) -> None:
        self._amplitude_in_deg = amplitude_in_deg
        self._frequency_in_hz = frequency_in_hz
        self._period_in_s = 1.0 / self._frequency_in_hz
        self._num_periods = num_full_periods
        self._delay_in_s = start_and_end_delay_in_s

    def sample(self, t: float) -> float:
        start = self._delay_in_s
        end = self._delay_in_s + self._num_periods * self._period_in_s

        value = 0.0
        if start <= t < end:
            value = self._amplitude_in_deg * math.sin(
                2.0 * math.pi * self._frequency_in_hz * (t - start)
            )

        return value

    @property
    def total_duration(self) -> float:
        duration = 2 * self._delay_in_s + self._num_periods * self._period_in_s
        return duration
