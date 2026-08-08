import os
from batch_evaluator import BatchEvaluator
from reach_sim_vs_real_evaluator import ReachSimVsRealEvaluator

BASE_DIR = "../../../../doc/rosbags/reach_policy_runs"
TARGET_TCP_POS = [0.35, -0.28, 0.7]
POLICY_TYPES = ["neither", "noise_only", "dr_only", "both"]
SEEDS = [1, 2, 3]


def evaluate_everything() -> None:
    """iterate over all policies and seeds to generate individual sim-vs-real trajectory plots and generate all aggregated batch plots"""
    if not os.path.exists(BASE_DIR):
        raise FileNotFoundError(f"Base directory for rosbags not found: {BASE_DIR}")

    print("generating individual trajectory plots...")
    for policy in POLICY_TYPES:
        for seed in SEEDS:
            sim_path = os.path.join(
                BASE_DIR, f"seed_{seed}", "sim", policy, "reach_policy_run_sim_0.mcap"
            )
            real_path = os.path.join(
                BASE_DIR, f"seed_{seed}", "robot", policy, "reach_policy_run_0.mcap"
            )

            if not os.path.exists(sim_path) or not os.path.exists(real_path):
                continue

            sim_bagfile = (sim_path, f"Sim ({policy}, Seed {seed})")
            real_bagfile = (real_path, f"Real ({policy}, Seed {seed})")

            evaluator = ReachSimVsRealEvaluator(
                sim_bagfile, real_bagfile, TARGET_TCP_POS
            )

            output_filename = f"trajectory_{policy}_seed_{seed}.pdf"

            try:
                evaluator.evaluate(output_filename)
            except ValueError:
                pass

    print("generating aggregated batch plots...")
    batch_evaluator = BatchEvaluator(BASE_DIR, TARGET_TCP_POS)
    batch_evaluator.evaluate()


if __name__ == "__main__":
    evaluate_everything()
