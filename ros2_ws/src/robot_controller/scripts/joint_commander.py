#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import tkinter as tk
from threading import Thread
import math

JOINT_NAMES = [
    "joint0_joint",
    "joint1_joint",
    "joint2_joint",
    "joint3_joint",
    "joint4_joint",
    "joint5_joint",
]


class JointCommander(Node):
    def __init__(self):
        super().__init__("joint_commander")
        self.pub = self.create_publisher(JointState, "/target_joint", 10)
        self.joint_positions = [0.0] * 6
        self.create_timer(0.1, self.timer_cb)  # 10 Hz

    def timer_cb(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = self.joint_positions
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = JointCommander()

    thread = Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()

    root = tk.Tk()
    root.title("Joint Controller")
    root.geometry("400x500")

    sliders = []

    def update_joint(val, idx):
        # Convert UI input (degrees) to ROS standard (radians)
        node.joint_positions[idx] = math.radians(float(val))

    for i in range(6):
        frame = tk.Frame(root)
        frame.pack(pady=5, fill="x", padx=20)

        lbl = tk.Label(frame, text=f"Joint {i + 1}:", width=8)
        lbl.pack(side="left")

        # Updated range to -270 to 270 degrees
        slider = tk.Scale(
            frame,
            from_=-270,
            to=270,
            resolution=1.0,
            orient="horizontal",
            length=250,
            command=lambda val, i=i: update_joint(val, i),
        )
        slider.set(0.0)
        slider.pack(side="right")
        sliders.append(slider)

    def reset_all():
        for s in sliders:
            s.set(0.0)

    btn_reset = tk.Button(root, text="Reset All to 0", command=reset_all, bg="#ffcccc")
    btn_reset.pack(pady=20)

    try:
        root.mainloop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
