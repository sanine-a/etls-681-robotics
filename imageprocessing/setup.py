from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'imageprocessing'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join("share", package_name, "launch"), glob("launch/*"))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        	'showimage=imageprocessing.showimage:main',
        	'object_classifier = imageprocessing.object_classifier:main',
        	'gesture_recognition = imageprocessing.gesture_recognition:main',
            'task_controller = imageprocessing.task_controller:main',
            'relay = imageprocessing.relay:main',
            'bottle_arm_node = imageprocessing.bottle_arm_node:main',
            'line_follower = imageprocessing.line_follower:main',
            'mission_controller = imageprocessing.mission_controller:main',
            'object_classifier_jack = imageprocessing.object_classifier_jack:main',
            'mission_controller_jack = imageprocessing.mission_controller_jack:main',
        ],
    },
)
