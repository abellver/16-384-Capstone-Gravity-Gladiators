# 10.4 Sword flourish, defined in joint space.

import os
import time
import numpy as np
from xarm7_lib import Robot

from saber_transform import load_transform, tip_pose

DT = 0.01
MAX_JOINT_SPEED = 0.6   # rad/s, peak speed of the fastest joint in each segment
MIN_TIP_Z = 100.0       # mm, the saber tip must stay above this
REAL_ARM = bool(os.environ.get("ROBOT_IP", "").strip())

# Joint offsets (rad) from the starting pose, for J1..J7.
# J1 swings the whole arm left/right, J6 raises/lowers the blade (negative = up),
# J5 tilts it, J7 turns it. The saber starts level and low, so raise it first.
WAYPOINTS = [
    [ 0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0],   # start (saber held level)
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.8,  0.0],   # raise the blade
    [-0.4, 0.0, 0.0, 0.0,  0.4, -0.8,  0.5],   # swing right, tilting and turning
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -1.0,  0.0],   # back to centre, blade high
    [ 0.4, 0.0, 0.0, 0.0, -0.4, -0.8, -0.5],   # swing left, tilting and turning
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.8,  1.2],   # centre, spin the blade around
    [ 0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0],   # back to start
]

# Simulator only: the arm starts folded, so begin from a lifted "holding the saber" pose
SIM_START = [0.0, 0.15, 0.0, 1.0, 0.0, 0.85, 0.0]


def min_jerk(tau):
    """0 -> 1 with zero velocity and acceleration at both ends."""
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


T_ee_tip = load_transform()

with Robot() as robot:
    if not REAL_ARM:
        robot.set_joint_targets(SIM_START, speed=0.5, wait=True)
    q0 = np.array(robot.joint_values, dtype=float)
    targets = [q0 + np.array(w) for w in WAYPOINTS]

    # Build the whole path and check every step before anything moves.
    qs = []
    for i, (qa, qb) in enumerate(zip(targets[:-1], targets[1:])):
        # min-jerk peak speed is 1.875x the average, so size the time from that
        T_seg = max(1.875 * np.max(np.abs(qb - qa)) / MAX_JOINT_SPEED, 0.5)
        for t in np.arange(0.0, T_seg, DT):
            q = qa + min_jerk(t / T_seg) * (qb - qa)
            violation = robot.check_safety(q)
            if violation is not None:
                raise SystemExit(f"Segment {i + 1} (waypoint {i + 1} -> {i + 2}) is unsafe: "
                                 f"{violation}. Not moving.")
            tip_z = tip_pose(q, T_ee_tip)[2, 3]
            if tip_z < MIN_TIP_Z:
                raise SystemExit(f"Segment {i + 1} (waypoint {i + 1} -> {i + 2}) puts the saber tip "
                                 f"too low (z = {tip_z:.0f} mm). Not moving.")
            qs.append(q)
    qs.append(targets[-1])
    print(f"Plan OK: {len(WAYPOINTS) - 1} segments, {len(qs) * DT:.1f} s.")

    input("Press Enter to flourish (hand on the e-stop)")
    next_tick = time.perf_counter()
    for q in qs:
        robot.servo_joints(q)
        next_tick += DT
        sleep = next_tick - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
    time.sleep(0.3)
    robot.stop()
    print("Done.")