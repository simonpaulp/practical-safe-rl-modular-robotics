from reach_performance_plotter import ReachPerformancePlotter

PATH_TO_BAGFILE = "../../../bags/policy_test_run_3/policy_test_run_3_0.mcap"
TARGET_TCP_POS = [0.35, -0.28, 0.7]

plotter = ReachPerformancePlotter(PATH_TO_BAGFILE, TARGET_TCP_POS)
plotter.visualize("TCP to target distance", "tcp_to_target.pdf")
