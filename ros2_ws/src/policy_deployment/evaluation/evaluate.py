import os
from batch_gap_evaluator import BatchGapEvaluator
from reach_sim_vs_real_evaluator import ReachSimVsRealEvaluator

BASE_DIR = "../../../../doc/rosbags/reach_policy_runs"
TARGET_TCP_POS = [0.35, -0.28, 0.7]
POLICY_TYPES = ["neither", "noise_only", "dr_only", "both"]
SEEDS = [1, 2, 3, 4, 5]


def generate_all_plots() -> None:
    """iterate over all policies and seeds to generate individual sim-vs-real trajectory plots, and finally generate the combined batch gap plot"""
    if not os.path.exists(BASE_DIR):
        raise FileNotFoundError(f"Base directory for rosbags not found: {BASE_DIR}")

    for policy in POLICY_TYPES:
        for seed in SEEDS:
            sim_path = os.path.join(
                BASE_DIR, f"seed_{seed}", "sim", policy, "reach_policy_run_sim_0.mcap"
            )
            real_path = os.path.join(
                BASE_DIR, f"seed_{seed}", "robot", policy, "reach_policy_run_0.mcap"
            )

            if not os.path.exists(sim_path) or not os.path.exists(real_path):
                print(f"warning: missing data for seed {seed}, policy {policy}")
                continue

            sim_bagfile = (sim_path, f"Sim ({policy}, Seed {seed})")
            real_bagfile = (real_path, f"Real ({policy}, Seed {seed})")

            evaluator = ReachSimVsRealEvaluator(
                sim_bagfile, real_bagfile, TARGET_TCP_POS
            )

            output_filename = f"trajectory_{policy}_seed_{seed}.pdf"

            try:
                evaluator.evaluate(output_filename)
            except ValueError as e:
                print(
                    f"warning: skipping seed {seed} of policy '{policy}' "
                    f"since it could not be evaluated: {e}"
                )

    print("generating combined trajectory gap plot...")
    batch_evaluator = BatchGapEvaluator(BASE_DIR, TARGET_TCP_POS)
    batch_evaluator.evaluate("trajectory_gap.pdf")


if __name__ == "__main__":
    generate_all_plots()
