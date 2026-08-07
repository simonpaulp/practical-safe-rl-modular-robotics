from reach_sim_vs_real_evaluator import ReachSimVsRealEvaluator

SIM_BAG_FILEPATH = (
    "../../../../doc/rosbags/reach_policy_runs/seed_1/sim/neither/reach_policy_run_sim_0.mcap",
    "sim",
)
ROBOT_BAG_FILEPATH = (
    "../../../../doc/rosbags/reach_policy_runs/seed_1/robot/neither/reach_policy_run_0.mcap",
    "robot",
)
TARGET_TCP_POS = [0.35, -0.28, 0.7]

plotter = ReachSimVsRealEvaluator(SIM_BAG_FILEPATH, ROBOT_BAG_FILEPATH, TARGET_TCP_POS)
plotter.evaluate("tcp_to_target.pdf")
