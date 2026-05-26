#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from profiles import PROFILE_REGISTRY
from publishers import PUBLISHER_REGISTRY


class SignalPublisherNode(Node):

    def __init__(self) -> None:
        super().__init__(
            'signal_publisher',
            automatically_declare_parameters_from_overrides=True,
        )

        topic = self._require('topic').string_value
        publisher_type = self._require('publisher_type').string_value
        profile_type = self._require('profile').string_value
        publish_rate_in_hz = self._require('publish_rate_in_hz').double_value
        joint_names = list(self._require('joint_names').string_array_value)
        joint_index = self._require('joint_index').integer_value

        profile_params = self._get_sub_namespace_as_dict('profile_params')

        # different publishers require different parameters, which is why
        # unused parameters are absorbed
        publisher_params = self._get_optional_sub_namespace_as_dict('publisher_params')

        self._profile = PROFILE_REGISTRY[profile_type](**profile_params)
        self._publisher = PUBLISHER_REGISTRY[publisher_type](
            node=self,
            topic=topic,
            joint_names=joint_names,
            target_joint_index=joint_index,
            publish_rate_in_hz=publish_rate_in_hz,
            **publisher_params,
        )

        self._t: float = 0.0
        self._dt: float = 1.0 / publish_rate_in_hz
        self._done: bool = False

        self.get_logger().info(
            'Signal publisher started\n'
            f'profile={profile_type}\n'
            f'publisher={publisher_type}\n'
            f'topic={topic}\n'
            f'publish frequency={publish_rate_in_hz:.1f} Hz\n'
            f'duration={self._profile.total_duration:.1f} s'
        )

        self._start_time = self.get_clock().now()
        self._timer = self.create_timer(self._dt, self._timer_callback)

    def _require(self, name: str):
        """reads a declared parameter and raises if it was never set via YAML"""
        param = self.get_parameter(name)
        if (param.type_ == rclpy.Parameter.Type.NOT_SET):
            raise RuntimeError(
                f"Required parameter '{name}' is not set. "
                f"Provide it via a YAML config or --ros-args -p."
            )
        param_value = param.get_parameter_value()
        return param_value

    def _get_sub_namespace_as_dict(self, prefix: str) -> dict:
        """reads prefix.* params and raises if none are found"""
        params = self.get_parameters_by_prefix(prefix)
        if not params:
            raise RuntimeError(
                f"No parameters found under '{prefix}.*'. "
                f"Check your YAML config."
            )
        params_dict = {key: p.value for key, p in params.items()}
        return params_dict

    def _get_optional_sub_namespace_as_dict(self, prefix: str) -> dict:
        """reads prefix.* params and returns empty dict if none are found"""
        params = self.get_parameters_by_prefix(prefix)
        params_dict = {key: p.value for key, p in params.items()}
        return params_dict
    
    @staticmethod
    def _degree_to_radians(degree: float) -> float:
        """converts degree into radians"""
        radians = math.radians(degree)
        return radians

    def _timer_callback(self) -> None:
        self._t = (self.get_clock().now() - self._start_time).nanoseconds * 1e-9
        if (self._t > self._profile.total_duration):
            if not self._done:
                self._done = True
                self.get_logger().info('Signal profile complete.')
                self._timer.cancel()
            return

        stamp = self.get_clock().now().to_msg()

        value = self._profile.sample(self._t)
        value_in_rad = self._degree_to_radians(value)
        self._publisher.publish(value_in_rad, stamp)

    @property
    def done(self) -> bool:
        return self._done

def main(args=None) -> None:
    rclpy.init(args=args)
    node = SignalPublisherNode()
    
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()