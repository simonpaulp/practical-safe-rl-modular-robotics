from reach_performance_plotter import ReachSimVsRealComparisonPlotter

BAGFILES = [
    ("../../../bags/policy_run_4/policy_run_4_0.mcap", "robot"),
    ("../../../bags/policy_sim_test_run_1/policy_sim_test_run_1_0.mcap", "sim"),
]
TARGET_TCP_POS = [0.35, -0.28, 0.7]

plotter = ReachSimVsRealComparisonPlotter(BAGFILES, TARGET_TCP_POS)
plotter.visualize("TCP to target distance", "tcp_to_target.pdf")
