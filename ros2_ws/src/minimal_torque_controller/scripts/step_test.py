#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import time
import math

JOINT_INDEX = 0
STEP_ANGLE_IN_DEGREES = 30
TIME_IN_HOME_IN_S = 3.0
HOLD_TIME_IN_S   = 5.0

JOINT_NAMES = [
    'joint0_joint',
    'joint1_joint',
    'joint2_joint',
    'joint3_joint',
    'joint4_joint',
    'joint5_joint',
]

PUBLISH_RATE_HZ = 10.0

class StepTest(Node):
    def __init__(self):
        super().__init__('step_test')
        self.pub = self.create_publisher(JointState, '/target_joint', 10)
        self.positions = [0.0] * 6

    def publish(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = list(self.positions)
        self.pub.publish(msg)

    def hold(self, seconds: float):
        rate = 1.0 / PUBLISH_RATE_HZ
        steps = int(seconds * PUBLISH_RATE_HZ)
        for _ in range(steps):
            self.publish()
            time.sleep(rate)
    
    def degree_to_radians(self, degree: float):
        radians = math.radians(degree)
        return radians


def main():
    rclpy.init()
    node = StepTest()

    node.get_logger().info(
        f'Step test: joint={JOINT_NAMES[JOINT_INDEX]}, '
        f'step angle={STEP_ANGLE_IN_DEGREES:.3f} degree,'
        f'hold time={HOLD_TIME_IN_S}s'
    )

    node.hold(TIME_IN_HOME_IN_S)

    angle_in_radians = node.degree_to_radians(STEP_ANGLE_IN_DEGREES)
    node.positions[JOINT_INDEX] = angle_in_radians
    node.hold(HOLD_TIME_IN_S)

    node.positions[JOINT_INDEX] = 0.0
    node.hold(TIME_IN_HOME_IN_S)

    node.get_logger().info('Test Finished.')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
