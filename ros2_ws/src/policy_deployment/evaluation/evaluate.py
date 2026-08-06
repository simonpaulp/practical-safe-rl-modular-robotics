from reach_performance_plotter import ReachSimVsRealEvaluator

SIM_BAG_FILEPATH = (
    "../../../../doc/rosbags/policy_sim_run_neither_seed_3/policy_sim_run_x0p35_yneg0p28_z0p70_2026_08_06-14_34_55_0.mcap",
    "simulation",
)
ROBOT_BAG_FILEPATH = (
    "../../../../doc/rosbags/policy_run_neither_seed_3/policy_run_x0p35_yneg0p28_z0p70_2026_08_06-14_24_10_0.mcap",
    "robot",
)
TARGET_TCP_POS = [0.35, -0.28, 0.7]

plotter = ReachSimVsRealEvaluator(SIM_BAG_FILEPATH, ROBOT_BAG_FILEPATH, TARGET_TCP_POS)
plotter.evaluate("tcp_to_target.pdf")
