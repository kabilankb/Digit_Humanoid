from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'digit_teleop'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='VR teleoperation node for Digit V4 upper body control',
    license='MIT',
    entry_points={
        'console_scripts': [
            'vr_teleop_node = digit_teleop.vr_teleop_node:main',
        ],
    },
)
