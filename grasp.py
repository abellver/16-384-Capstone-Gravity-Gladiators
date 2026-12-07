import numpy as np
import importlib
from xarm7_lib import Robot

_kin = importlib.import_module("6_2_inverse_kinematics")
move_ee = _kin.move_ee

saved_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

distance_mm = 85.0

with Robot() as robot:
    print("Moving to the saved pose")
    robot.set_joint_targets(saved_joints, speed=0.3, wait=True)

    print("Opening the gripper")
    robot.grip(1.0)

    print(f"Moving down {distance_mm} mm")
    move_ee(robot, dp=[0.0, 0.0, -distance_mm])

    print("Closing the gripper")
    robot.grip(0.0)
    input("Check that the arm is holding the saber, then press Enter to lift it")

    print(f"Moving up {distance_mm} mm")
    move_ee(robot, dp=[0.0, 0.0, distance_mm])

    robot.stop()
    print("Done")