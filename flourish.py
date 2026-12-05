# 10.4 Sword flourish, defined in joint space.

import os
import time
import numpy as np
from xarm7_lib import Robot

from saber_transform import load_transform, tip_pose
from IKGradientDescent import JOINT_LIMITS

DT = 0.01
MAX_JOINT_SPEED = 0.6   # rad/s, peak speed of the fastest joint in each segment
MIN_TIP_Z = 100.0       # mm, the saber tip must stay above this
BLADE_LENGTH = 255.0    # mm, lit blade, measured back from the tip
BOX_MARGIN = 30.0       # mm, keep both ends of the blade this far inside the safety box
REAL_ARM = bool(os.environ.get("ROBOT_IP", "").strip())

# Joint offsets (rad) from FLOURISH_START, for J1..J7.
# J1 swings the whole arm left/right, J6 raises/lowers the blade (negative = up),
# J5 tilts it, J7 turns it. The saber starts level and low, so raise it first.
WAYPOINTS = [
    [ 0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0],   # start (saber held level)
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.8,  0.0],   # raise the blade
    [-0.3, 0.0, 0.0, 0.0,  0.4, -0.8,  0.5],   # swing right, tilting and turning
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.9,  0.0],   # back to centre, blade high
    [ 0.3, 0.0, 0.0, 0.0, -0.4, -0.8, -0.5],   # swing left, tilting and turning
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.8,  1.2],   # centre, spin the blade around
    [ 0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0],   # back to start
]

# The flourish always starts from this pose (saber level, tip about (0.65, 0, 0.26) m),
# so the same offsets make the same motion wherever the arm was before.
FLOURISH_START = [0.0, -0.5, 0.0, 0.8, 0.0, 1.3, 0.0]


def min_jerk(tau):
    """0 -> 1 with zero velocity and acceleration at both ends."""
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


T_ee_tip = load_transform()

with Robot(visualize=False) as robot:
    if not REAL_ARM:
        robot.set_joint_targets(FLOURISH_START, speed=0.5, wait=True)
    q0 = np.array(robot.joint_values, dtype=float)
    # First segment: from wherever the arm is to FLOURISH_START (checked like the rest).
    targets = [q0] + [np.array(FLOURISH_START) + np.array(w) for w in WAYPOINTS]
    box_mm = np.array(robot.guard.box) * 1000.0   # safety box, m -> mm

    # Build the whole path and check every step before anything moves.
    qs = []
    for i, (qa, qb) in enumerate(zip(targets[:-1], targets[1:])):
        # min-jerk peak speed is 1.875x the average, so size the time from that
        T_seg = max(1.875 * np.max(np.abs(qb - qa)) / MAX_JOINT_SPEED, 0.5)
        for t in np.arange(0.0, T_seg, DT):
            q = qa + min_jerk(t / T_seg) * (qb - qa)
            violation = robot.check_safety(q)
            if violation is not None:
                raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) is unsafe: "
                                 f"{violation}. Not moving.")
            if np.any(q < JOINT_LIMITS[:, 0]) or np.any(q > JOINT_LIMITS[:, 1]):
                raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) takes a joint "
                                 f"past its limit. Not moving.")
            T_tip = tip_pose(q, T_ee_tip)
            tip_z = T_tip[2, 3]
            if tip_z < MIN_TIP_Z:
                raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) puts the saber tip "
                                 f"too low (z = {tip_z:.0f} mm). Not moving.")
            hilt = T_tip[:3, 3] - BLADE_LENGTH * T_tip[:3, 2]   # other end of the lit blade
            for end in (T_tip[:3, 3], hilt):
                if np.any(end < box_mm[:, 0] + BOX_MARGIN) or np.any(end > box_mm[:, 1] - BOX_MARGIN):
                    raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) takes the saber "
                                     f"blade out of the safety box ({np.round(end)} mm). Not moving.")
            qs.append(q)
    qs.append(targets[-1])
    print(f"Plan OK: {len(targets) - 1} segments (the first one moves to the start pose), "
          f"{len(qs) * DT:.1f} s.")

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
    