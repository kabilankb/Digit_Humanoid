"""Launch the VR teleoperation node for Digit V4 upper body control."""

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory('digit_teleop')
    config_file = os.path.join(pkg_dir, 'config', 'vr_teleop.yaml')

    return LaunchDescription([
        Node(
            package='digit_teleop',
            executable='vr_teleop_node',
            name='vr_teleop_node',
            parameters=[config_file],
            output='screen',
        ),
    ])
