import matplotlib as mpl

POLICY_TYPES = ["neither", "noise_only", "dr_only", "both"]
SEEDS = [1, 2, 3]

POLICY_DISPLAY_NAMES = {
    "neither": "neither",
    "noise_only": "NI only",
    "dr_only": "DR only",
    "both": "both",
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
    """convert a raw policy directory name to its display-friendly label"""
    return POLICY_DISPLAY_NAMES.get(raw_name, raw_name.replace("_", " ").title())


def get_seed_marker(seed: int) -> str:
    """return a consistent marker shape for a given seed, cycling through SEED_MARKERS"""
    return SEED_MARKERS[SEEDS.index(seed) % len(SEED_MARKERS)]
