from reach_performance_plotter import ReachSimVsRealEvaluator

BAGFILES = [
    ("../../../bags/policy_run_4/policy_run_4_0.mcap", "RobCo"),
    ("../../../bags/policy_sim_test_run_1/policy_sim_test_run_1_0.mcap", "Simulation"),
]
TARGET_TCP_POS = [0.35, -0.28, 0.7]

plotter = ReachSimVsRealEvaluator(BAGFILES, TARGET_TCP_POS)
plotter.evaluate("tcp_to_target.pdf")
