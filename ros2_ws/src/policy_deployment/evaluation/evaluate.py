from batch_gap_evaluator import BatchGapEvaluator

BASE_DIR = "../../../../doc/rosbags/reach_policy_runs"
TARGET_TCP_POS = [0.35, -0.28, 0.7]

evaluator = BatchGapEvaluator(BASE_DIR, TARGET_TCP_POS)
evaluator.evaluate("trajectory_gap.pdf")
