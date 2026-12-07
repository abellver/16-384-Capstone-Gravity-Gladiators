import os
import time
import numpy as np
from xarm7_lib import Robot

from saber_transform import load_transform, tip_pose
from IKGradientDescent import joint_limits

dt = 0.01
max_joint_speed = 0.6   # rad/s
min_tip_position = 100.0 # mm
blade_length = 255.0    # mm
box_margin = 30.0       # mm
real_arm = bool(os.environ.get("ROBOT_IP", "").strip())


waypoints = [
    [ 0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0],   # start
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.8,  0.0],   # raise the blade
    [-0.3, 0.0, 0.0, 0.0,  0.4, -0.8,  0.5],   # swing right
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.9,  0.0],   # back to center
    [ 0.3, 0.0, 0.0, 0.0, -0.4, -0.8, -0.5],   # swing left
    [ 0.0, 0.0, 0.0, 0.0,  0.0, -0.8,  1.2],   # center, spin the blade around
    [ 0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0],   # back to start
]

flourish_start = [0.0, -0.5, 0.0, 0.8, 0.0, 1.3, 0.0]


def min_jerk(tau):
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5

T_ee_tip = load_transform()

with Robot(visualize=False) as robot:
    if not real_arm:
        robot.set_joint_targets(flourish_start, speed=0.5, wait=True)
    q0 = np.array(robot.joint_values, dtype=float)
    targets = [q0] + [np.array(flourish_start) + np.array(w) for w in waypoints]
    box_mm = np.array(robot.guard.box) * 1000.0   # safety box, m -> mm

    # Build the whole path and check every step before anything moves.
    qs = []
    for i, (qa, qb) in enumerate(zip(targets[:-1], targets[1:])):
        T_seg = max(1.875 * np.max(np.abs(qb - qa)) / max_joint_speed, 0.5)
        for t in np.arange(0.0, T_seg, dt):
            q = qa + min_jerk(t / T_seg) * (qb - qa)
            violation = robot.check_safety(q)
            if violation is not None:
                raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) is unsafe: "
                                 f"{violation}. Not moving.")
            if np.any(q < joint_limits[:, 0]) or np.any(q > joint_limits[:, 1]):
                raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) takes a joint "
                                 f"past its limit. Not moving.")
            T_tip = tip_pose(q, T_ee_tip)
            tip_z = T_tip[2, 3]
            if tip_z < min_tip_position:
                raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) puts the saber tip "
                                 f"too low (z = {tip_z:.0f} mm). Not moving.")
            hilt = T_tip[:3, 3] - blade_length * T_tip[:3, 2]   # other end of the lit blade
            for end in (T_tip[:3, 3], hilt):
                if np.any(end < box_mm[:, 0] + box_margin) or np.any(end > box_mm[:, 1] - box_margin):
                    raise SystemExit(f"Segment {i + 1} (waypoint {i} -> {i + 1}) takes the saber "
                                     f"blade out of the safety box ({np.round(end)} mm). Not moving.")
            qs.append(q)
    qs.append(targets[-1])
    print(f"Plan OK: {len(targets) - 1} segments (the first one moves to the start pose), "
          f"{len(qs) * dt:.1f} s.")

    input("Press Enter to flourish (hand on the e-stop)")
    next_tick = time.perf_counter()
    for q in qs:
        robot.servo_joints(q)
        next_tick += dt
        sleep = next_tick - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
    time.sleep(0.3)
    robot.stop()
    print("Done.")