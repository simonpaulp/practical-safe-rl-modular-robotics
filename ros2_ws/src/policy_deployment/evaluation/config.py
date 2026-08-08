import matplotlib as mpl

POLICY_TYPES = ["neither", "noise_only", "dr_only", "both"]

# controller-gain variants; "both" is reused from POLICY_TYPES since it
# represents the unmodified/normal-gain robot run
STIFFNESS_VARIANTS = [r"less_stiff", "both", "more_stiff"]

SEEDS = [1, 2, 3]

POLICY_DISPLAY_NAMES = {
    "neither": "Raw",
    "noise_only": "NI",
    "dr_only": "DR",
    "both": r"DR \& NI",
    "less_stiff": r"$0.5w$",
    "more_stiff": r"$1.5w$",
}

# markers cycled through for individual seeds in scatter plots; extend if more seeds are added
SEED_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

PLOT_RC_PARAMS = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 24,
}


def apply_plot_style() -> None:
    """apply the shared matplotlib/LaTeX rc params used by all plotters"""
    mpl.rcParams.update(PLOT_RC_PARAMS)


def format_policy_name(raw_name: str) -> str:
    """convert a raw policy or stiffness-variant directory name to its display-friendly label"""
    return POLICY_DISPLAY_NAMES.get(raw_name, raw_name.replace("_", " ").title())


def get_seed_marker(seed: int) -> str:
    """return a consistent marker shape for a given seed, cycling through SEED_MARKERS"""
    return SEED_MARKERS[SEEDS.index(seed) % len(SEED_MARKERS)]
