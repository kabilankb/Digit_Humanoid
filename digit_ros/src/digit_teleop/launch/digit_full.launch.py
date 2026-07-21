"""Full launch: Gazebo simulation + VR teleoperation for Digit V4."""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    gazebo_pkg = get_package_share_directory('digit_gazebo')
    teleop_pkg = get_package_share_directory('digit_teleop')

    return LaunchDescription([
        # Launch Gazebo with robot and controllers
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(gazebo_pkg, 'launch', 'digit_gazebo.launch.py')
            )
        ),
        # Launch VR teleop node
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(teleop_pkg, 'launch', 'vr_teleop.launch.py')
            )
        ),
    ])
