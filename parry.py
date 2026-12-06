# 10.3 Parry: cross the TA's saber in an X, hitting the middle of their blade.
import time
import numpy as np
from xarm7_lib import Robot
from libcapstone import LightsaberDetector

from IKGradientDescent import inverse_kinematics, check_solution
from saber_transform import load_transform, tip_pose, ee_pose_for_tip, read_saber_points_median
from milestone2_saber import rotation_between
from linear_motion import trapezoid

TA_COLOR = "green"   # TA saber color
GAP = 25.0            # (mm) our saber radius + their saber radius
L_C = 130.0           # (mm), where on our saber we hit, measured back from the tip
STANDOFF = 70.0       # (mm), start this far back, then slide in
DT = 0.01
MAX_STEP_JUMP = 0.02  # (rad) largest joint change between two servo setpoints


def ee_target(R_tip, tip, T_ee_tip):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_tip, tip
    return ee_pose_for_tip(T, T_ee_tip)


T_ee_tip = load_transform()
detector = LightsaberDetector()

with Robot() as robot:
    robot.register_visualizer(detector)
    input("Hold TA saber still, then press Enter")

    # NEW: stop cleanly if the camera can't see the TA's saber
    pts = read_saber_points_median(detector, n=25, color=TA_COLOR)
    if pts is None:
        raise SystemExit("TA saber not seen. Check TA_COLOR and that it's in the camera view.")
    A, B = pts
    print(f"TA saber ends (mm): {np.round(A, 1)}  {np.round(B, 1)}")

    # Geometry of the X
    a = (B - A) / np.linalg.norm(B - A)          # their saber direction
    P = (A + B) / 2                              # middle of their saber
    q = np.array(robot.joint_values, dtype=float)
    R_now = tip_pose(q, T_ee_tip)[:3, :3]
    u = R_now[:, 2] - (R_now[:, 2] @ a) * a      # our saber dir, perpendicular to theirs
    if np.linalg.norm(u) < 0.2:                  # our saber is nearly parallel to theirs
        u = np.cross(a, np.array([0, 0, 267.0]) - P)
    u /= np.linalg.norm(u)
    m = np.cross(a, u)
    m /= np.linalg.norm(m)
    if m @ (np.array([0, 0, 267.0]) - P) < 0:    # m points from their saber toward the robot
        m = -m
    R_tip = rotation_between(R_now[:, 2], u) @ R_now
    tip_contact = P + GAP * m + L_C * u          # our hit point lands GAP from their centre line
    tip_ready = tip_contact + STANDOFF * m

    # Ready pose
    T_ready = ee_target(R_tip, tip_ready, T_ee_tip)
    q, _, _ = inverse_kinematics(T_ready, q)
    ok, pos_err, rot_err = check_solution(T_ready, q)
    if not ok:
        raise SystemExit(f"IK can't reach the ready pose ({pos_err:.1f} mm, "
                         f"{rot_err:.3f} rad off). Not moving.")
    violation = robot.check_safety(q)
    if violation is not None:
        raise SystemExit(f"Ready pose is outside the safety limits: {violation}. Not moving.")
    q_ready = q

    # Ramped approach along -m (like in stab.py)
    _, s, _ = trapezoid(STANDOFF, 40.0, 150.0, DT)
    qs = []
    for si in s:
        T_ee = ee_target(R_tip, tip_ready - si * m, T_ee_tip)
        q, _, _ = inverse_kinematics(T_ee, q)
        if not check_solution(T_ee, q)[0]:
            raise SystemExit("IK failed on the approach. Not moving.")
        if robot.check_safety(q) is not None:
            raise SystemExit("Approach leaves the safety limits. Not moving.")
        if np.max(np.abs(q - (qs[-1] if qs else q_ready))) > MAX_STEP_JUMP:
            raise SystemExit("Joint jump on the approach (near a singularity?). Not moving.")
        qs.append(q)

    print(f"Plan OK: ready pose {STANDOFF:.0f} mm back, then {len(qs) * DT:.1f} s approach.")
    input("Press Enter to move to the ready pose (hand on the e-stop)")
    robot.set_joint_targets(q_ready, speed=0.3, wait=True)
    input("Check the blades line up, then press Enter to parry")
    for q in qs:
        robot.servo_joints(q)
        time.sleep(DT)
    input("Holding the block. Press Enter to back off")
    for q in qs[::-1]:
        robot.servo_joints(q)
        time.sleep(DT)
    robot.stop()