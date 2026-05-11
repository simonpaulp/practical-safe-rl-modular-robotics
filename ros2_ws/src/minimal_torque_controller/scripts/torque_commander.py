#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import tkinter as tk
from threading import Thread

class TorqueCommander(Node):
    def __init__(self):
        super().__init__('torque_commander')
        self.pub = self.create_publisher(
            Float64MultiArray, '/torque_controller/commands', 10)
        
        # Internal state for the 6 joints
        self.torques = [0.0] * 6
        self.create_timer(0.01, self.timer_cb)  # 100 Hz

    def timer_cb(self):
        msg = Float64MultiArray()
        msg.data = self.torques
        self.pub.publish(msg)

def main():
    rclpy.init()
    node = TorqueCommander()

    # Run ROS 2 spin in a separate thread
    thread = Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()

    # --- UI Setup ---
    root = tk.Tk()
    root.title("Torque Controller")
    root.geometry("400x500")

    sliders = []

    def update_torque(val, idx):
        node.torques[idx] = float(val)

    # Create 6 sliders
    for i in range(6):
        frame = tk.Frame(root)
        frame.pack(pady=5, fill='x', padx=20)
        
        lbl = tk.Label(frame, text=f"Joint {i+1}:", width=8)
        lbl.pack(side='left')
        
        slider = tk.Scale(
            frame, from_=-10, to=10, resolution=0.1, 
            orient='horizontal', length=250,
            command=lambda val, i=i: update_torque(val, i)
        )
        slider.set(0.0)
        slider.pack(side='right')
        sliders.append(slider)

    # Reset Button
    def reset_all():
        for s in sliders:
            s.set(0.0)

    btn_reset = tk.Button(root, text="Reset All to 0", command=reset_all, bg="#ffcccc")
    btn_reset.pack(pady=20)

    try:
        root.mainloop()
    finally:
        # Cleanup
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()