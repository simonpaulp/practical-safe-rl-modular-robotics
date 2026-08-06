from reach_performance_plotter import ReachSimVsRealEvaluator

SIM_BAG_FILEPATH = (
    "../../../../doc/rosbags/reach_policy_runs/seed_3/robot/dr_and_noise/policy_run_x0p35_yneg0p28_z0p70_2026_08_06-14_08_14_0.mcap",
    "early_robot",
)
ROBOT_BAG_FILEPATH = (
    "../../../../doc/rosbags/reach_policy_runs/seed_3/reach_policy_run/reach_policy_run_0.mcap",
    "early_robot",
)
TARGET_TCP_POS = [0.35, -0.28, 0.7]

plotter = ReachSimVsRealEvaluator(SIM_BAG_FILEPATH, ROBOT_BAG_FILEPATH, TARGET_TCP_POS)
plotter.evaluate("tcp_to_target.pdf")
