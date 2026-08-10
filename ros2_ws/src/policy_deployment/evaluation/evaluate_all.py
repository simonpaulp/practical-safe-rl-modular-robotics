import os

from batch_evaluator import BatchEvaluator, make_fixed_sim_variant_resolver
from config import POLICY_TYPES, SEEDS, STIFFNESS_VARIANTS, format_policy_name
from reach_sim_vs_real_evaluator import ReachSimVsRealEvaluator

BASE_DIR = "../../../../doc/rosbags/reach_policy_runs"
TARGET_TCP_POS = [0.35, -0.28, 0.7]

# the controller-gain comparison always compares against the normal-gain
# sim run, since only the robot's controller gains change between variants
STIFFNESS_SIM_REFERENCE_VARIANT = "both"


def evaluate_everything() -> None:
    """iterate over all policies and seeds to generate individual sim-vs-real
    trajectory plots sharing a common x-limit, then generate all aggregated
    batch plots"""
    if not os.path.exists(BASE_DIR):
        raise FileNotFoundError(f"Base directory for rosbags not found: {BASE_DIR}")

    print("computing individual trajectory comparisons...")
    computed_results = _compute_all_pairs()

    shared_x_limit = _determine_shared_x_limit(computed_results)

    print("generating individual trajectory plots...")
    for output_path, (
        evaluator,
        full_results,
        mean_squared_gap,
    ) in computed_results.items():
        evaluator.plot(
            full_results, mean_squared_gap, output_path, x_limit=shared_x_limit
        )

    print("generating aggregated policy-type batch plots...")
    policy_batch_evaluator = BatchEvaluator(BASE_DIR, TARGET_TCP_POS, POLICY_TYPES)
    policy_batch_evaluator.evaluate("trajectory_gap.pdf", "combined_time_metrics.pdf")

    print("generating aggregated controller-gain batch plots...")
    stiffness_batch_evaluator = BatchEvaluator(
        BASE_DIR,
        TARGET_TCP_POS,
        STIFFNESS_VARIANTS,
        make_fixed_sim_variant_resolver(STIFFNESS_SIM_REFERENCE_VARIANT),
    )
    stiffness_batch_evaluator.evaluate(
        "trajectory_gap_stiffness.pdf", "combined_time_metrics_stiffness.pdf"
    )


def _compute_all_pairs() -> dict[
    str, tuple[ReachSimVsRealEvaluator, dict, float | None]
]:
    """construct and run compute() for every seed/variant pair that has both
    a sim and a real bag file, keyed by its output plot path; computing
    upfront (instead of at plot time) lets the shared x-limit be determined
    before any plot is drawn without reading each bag twice"""
    computed_results = {}
    comparisons = []

    for policy in POLICY_TYPES:
        comparisons.append((policy, policy, policy))

    for stiffness in STIFFNESS_VARIANTS:
        if stiffness == "both":
            continue
        comparisons.append((STIFFNESS_SIM_REFERENCE_VARIANT, stiffness, stiffness))

    for sim_variant, real_variant, output_prefix in comparisons:
        for seed in SEEDS:
            sim_path = os.path.join(
                BASE_DIR,
                f"seed_{seed}",
                "sim",
                sim_variant,
                "reach_policy_run_sim_0.mcap",
            )
            real_path = os.path.join(
                BASE_DIR,
                f"seed_{seed}",
                "robot",
                real_variant,
                "reach_policy_run_0.mcap",
            )

            if not os.path.exists(sim_path) or not os.path.exists(real_path):
                continue

            sim_display_name = format_policy_name(sim_variant)
            real_display_name = format_policy_name(real_variant)

            sim_bagfile = (sim_path, f"simulation ({sim_display_name}, seed {seed})")
            robot_bagfile = (real_path, f"robot ({real_display_name}, seed {seed})")

            evaluator = ReachSimVsRealEvaluator(
                sim_bagfile, robot_bagfile, TARGET_TCP_POS
            )

            try:
                full_results, mean_squared_gap = evaluator.compute()
            except ValueError:
                continue

            output_path = f"trajectory_{output_prefix}_seed_{seed}.pdf"
            computed_results[output_path] = (evaluator, full_results, mean_squared_gap)

    return computed_results


def _determine_shared_x_limit(
    computed_results: dict[str, tuple[ReachSimVsRealEvaluator, dict, float | None]],
) -> float | None:
    """return the longest functional end time (own_end_time, i.e. when the
    target was reached) across all computed sim/real runs, so every
    individual trajectory plot can share the same x-limit without being
    stretched by a run's idle post-goal recording tail; returns None if no
    pair could be evaluated"""
    functional_end_times = []
    for _, full_results, _ in computed_results.values():
        if not full_results:
            continue
        functional_end_times.extend(r["own_end_time"] for r in full_results.values())

    return max(functional_end_times) if functional_end_times else None


if __name__ == "__main__":
    evaluate_everything()
