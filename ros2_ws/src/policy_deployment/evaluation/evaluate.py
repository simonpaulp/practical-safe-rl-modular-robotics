from reach_performance_plotter import ReachSimVsRealEvaluator

SIM_BAG_FILEPATH = (
    "../../../bags/policy_sim_test_run_1/policy_sim_test_run_1_0.mcap",
    "simulation",
)
ROBOT_BAG_FILEPATH = ("../../../bags/policy_run_4/policy_run_4_0.mcap", "robot")
TARGET_TCP_POS = [0.35, -0.28, 0.7]

plotter = ReachSimVsRealEvaluator(ROBOT_BAG_FILEPATH, SIM_BAG_FILEPATH, TARGET_TCP_POS)
plotter.evaluate("tcp_to_target.pdf")
