from reach_sim_vs_real_evaluator import ReachSimVsRealEvaluator

TARGET_TCP_POS = [0.35, -0.28, 0.7]
SIM_BAG_PATH = "../../../../doc/rosbags/reach_policy_runs/seed_1/sim/both/reach_policy_run_sim_0.mcap"
REAL_BAG_PATH = "../../../../doc/rosbags/reach_policy_runs/seed_1/robot/both/reach_policy_run_0.mcap"
OUTPUT_FILENAME = "trajectory_comparison.pdf"


def evaluate_sim_real_pair(
    sim_bag_path: str, real_bag_path: str, output_path: str
) -> None:
    """compare a single sim and real bag file and plot their L2-distance-to-target curves"""
    sim_bagfile = (sim_bag_path, "simulation")
    real_bagfile = (real_bag_path, "robot")

    evaluator = ReachSimVsRealEvaluator(sim_bagfile, real_bagfile, TARGET_TCP_POS)
    evaluator.evaluate(output_path)


if __name__ == "__main__":
    evaluate_sim_real_pair(SIM_BAG_PATH, REAL_BAG_PATH, OUTPUT_FILENAME)
