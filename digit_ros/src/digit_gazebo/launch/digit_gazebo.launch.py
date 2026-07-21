"""Launch Digit V4 in Gazebo with ros2_control upper body controllers."""

import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    description_pkg = get_package_share_directory('digit_description')
    gazebo_pkg = get_package_share_directory('digit_gazebo')

    # Ensure Gazebo can find ROS plugins (factory, init, ros2_control)
    ros_humble = '/opt/ros/humble'
    gazebo_plugin_path = os.pathsep.join([
        os.path.join(ros_humble, 'lib'),
        os.environ.get('GAZEBO_PLUGIN_PATH', ''),
    ])
    gazebo_model_path = os.pathsep.join([
        os.path.join(description_pkg, '..'),
        os.environ.get('GAZEBO_MODEL_PATH', ''),
    ])

    xacro_file = os.path.join(description_pkg, 'urdf', 'digit.urdf.xacro')
    robot_description = Command(['xacro ', xacro_file])

    world_file = os.path.join(gazebo_pkg, 'worlds', 'empty.world')

    gui_arg = DeclareLaunchArgument('gui', default_value='true',
                                     description='Launch Gazebo GUI')
    verbose_arg = DeclareLaunchArgument('verbose', default_value='false',
                                         description='Verbose Gazebo output')

    # Gazebo server + client
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('gazebo_ros'),
                'launch', 'gazebo.launch.py',
            )
        ),
        launch_arguments={
            'world': world_file,
            'gui': LaunchConfiguration('gui'),
            'verbose': LaunchConfiguration('verbose'),
        }.items(),
    )

    # Robot state publisher
    robot_state_pub = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen',
    )

    # Spawn robot in Gazebo — delayed 10s to let gzserver fully initialize
    # Uses system python3.10 explicitly to avoid venv/uv conflicts
    spawn_entity = TimerAction(
        period=10.0,
        actions=[
            ExecuteProcess(
                cmd=[
                    '/usr/bin/python3',
                    '/opt/ros/humble/lib/gazebo_ros/spawn_entity.py',
                    '-topic', 'robot_description',
                    '-entity', 'digit',
                    '-x', '0.0',
                    '-y', '0.0',
                    '-z', '0.0',
                    '-timeout', '120',
                ],
                output='screen',
            ),
        ],
    )

    # Controllers — delayed 25s to let spawn complete and ros2_control plugin load
    controller_spawners = TimerAction(
        period=25.0,
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
                output='screen',
            ),
        ],
    )

    # Upper body + leg controllers — delayed 35s (after joint_state_broadcaster is up)
    arm_leg_spawners = TimerAction(
        period=35.0,
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=['upper_body_controller', '--controller-manager', '/controller_manager'],
                output='screen',
            ),
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=['leg_controller', '--controller-manager', '/controller_manager'],
                output='screen',
            ),
        ],
    )

    return LaunchDescription([
        SetEnvironmentVariable('GAZEBO_PLUGIN_PATH', gazebo_plugin_path),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', gazebo_model_path),
        gui_arg,
        verbose_arg,
        gazebo,
        robot_state_pub,
        spawn_entity,
        controller_spawners,
        arm_leg_spawners,
    ])
