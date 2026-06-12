from .step import StepProfile
from .sine import SineProfile

PROFILE_REGISTRY: dict = {
    "step": StepProfile,
    "sine": SineProfile,
}
