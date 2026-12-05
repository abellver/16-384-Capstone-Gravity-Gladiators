# 10.2 Stab
# Point the blade at a target on the plane, then push the tip straight along the
# blade's own axis into the target with a ramped (trapezoidal) linear motion in
# end effector space, hold, and retract the same way.
#
# Needs plane.json (Milestone 2, 9.3) and T_ee_tip.json (9.2) in this folder.
# Real arm:  set ROBOT_IP, then  python stab.py
# Simulator: leave ROBOT_IP unset (uses demo values if those files are missing)

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from xarm7_lib import Robot

from IKGradientDescent import inverse_kinematics, check_solution
from saber_transform import load_transform, tip_pose, ee_pose_for_tip
from milestone2_saber import rotation_between

# ---------------- Settings ----------------
STAB_DEPTH = 0.20       # m, how far the tip travels from the ready pose to the target
MAX_VEL = 0.12          # m/s, cruise speed of the tip
MAX_ACC = 0.40          # m/s^2, ramp up / ramp down rate
DT = 0.01               # s, servo period (100 Hz)
HOLD_AT_TARGET = 0.6    # s, pause with the tip at the target before retracting
TARGET_OFFSET = (0.0, 0.0)   # m, move the target within the plane from the centroid (along e1, e2)
MAX_STEP_JUMP = 0.02    # rad, largest allowed joint change between two servo setpoints
# ------------------------------------------

REAL_ARM = bool(os.environ.get("ROBOT_IP", "").strip())


# Trapezoidal profile over distance L (same idea as 10.1). If L is too short to
# reach max_vel, it falls back to a triangle profile instead of failing.
def trapezoid(L, max_vel, max_acc, dt):
    if L <= max_vel ** 2 / max_acc:
        max_vel = np.sqrt(L * max_acc)          # triangle: peak speed it can reach
    t_acc = max_vel / max_acc
    t_cruise = (L - max_vel * t_acc) / max_vel
    T = 2 * t_acc + t_cruise

    times = np.append(np.arange(0.0, T, dt), T)
    s, sdot = [], []
    for t in times:
        if t < t_acc:                            # accelerating
            s.append(0.5 * max_acc * t ** 2)
            sdot.append(max_acc * t)
        elif t < t_acc + t_cruise:               # cruising
            s.append(0.5 * max_acc * t_acc ** 2 + max_vel * (t - t_acc))
            sdot.append(max_vel)
        else:                                    # decelerating
            s.append(L - 0.5 * max_acc * (T - t) ** 2)
            sdot.append(max_acc * (T - t))
    return times, np.array(s), np.array(sdot)


# Plane and gripper-to-tip transform. Demo values only in the simulator.
def load_inputs():
    try:
        with open("plane.json") as f:
            plane = json.load(f)
        n, c = np.array(plane["n"], float), np.array(plane["centroid"], float)
        T_ee_tip = load_transform()
    except FileNotFoundError as e:
        if REAL_ARM:
            raise SystemExit(f"{e.filename} is missing. Run the plane calibration and "
                             f"the gripper-to-tip calibration first.")
        print("Simulator: plane.json / T_ee_tip.json not found, using demo values.")
        n, c = np.array([1.0, 0.0, 0.0]), np.array([0.95, 0.05, 0.35])
        T_ee_tip = np.eye(4)                     # demo saber: blade along ee x, 500 mm
        T_ee_tip[:3, 0], T_ee_tip[:3, 1], T_ee_tip[:3, 2] = [0, 0, -1], [0, 1, 0], [1, 0, 0]
        T_ee_tip[:3, 3] = [500.0, 0.0, 0.0]
    return n / np.linalg.norm(n), c, T_ee_tip


def main():
    n, c, T_ee_tip = load_inputs()

    # Stab direction: perpendicular into the plane, pointing away from the robot
    # (same normal convention as slerp_motion.py).
    if n @ c < 0:
        n = -n
    d = n

    # In-plane axes, to place the target away from the centroid if wanted.
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ready = c + TARGET_OFFSET[0] * e1 + TARGET_OFFSET[1] * e2   # tip before the stab, on the plane
    target = ready + STAB_DEPTH * d               # tip pose before the stab, blade aimed at target

    print(f"Target on the plane (m): {np.round(target, 3)}")
    print(f"Ready tip position (m):  {np.round(ready, 3)}")
    print(f"Stab direction:          {np.round(d, 3)}")

    # Ramped profile along the blade axis.
    times, s, sdot = trapezoid(STAB_DEPTH, MAX_VEL, MAX_ACC, DT)
    pos_in = ready + np.outer(s, d)
    vel_in = np.outer(sdot, d)

    with Robot() as robot:
        q = np.array(robot.joint_values, dtype=float)

        # Blade orientation: z along d, turned from the current saber orientation by
        # the smallest rotation. Held constant, so the tip moves along the blade axis.
        R_now = tip_pose(q, T_ee_tip)[:3, :3]
        R_tip = rotation_between(R_now[:, 2], d) @ R_now

        def ee_target(p_m):
            T_tip = np.eye(4)
            T_tip[:3, :3] = R_tip
            T_tip[:3, 3] = p_m * 1000.0          # m -> mm
            return ee_pose_for_tip(T_tip, T_ee_tip)

        # Ready pose: solve from the current joints, a big move done with set_joint_targets.
        T_ready = ee_target(ready)
        q_ready, _, _ = inverse_kinematics(T_ready, q)
        ok, pos_err, rot_err = check_solution(T_ready, q_ready)
        if not ok:
            raise SystemExit(f"IK failed for the ready pose ({pos_err:.1f} mm off). Not moving.")
        
        violation = robot.check_safety(q_ready)
        if violation is not None:
            raise SystemExit(f"Ready pose is not safe: {violation}. Not moving.")

        violation, _ = robot.guard.check_path(q, q_ready)
        if violation is not None:
            raise SystemExit(f"The move to the ready pose is not safe: {violation}. Not moving.")

        # Stab path: one IK per step, each warm-started from the previous solution.
        print("Solving IK for every step of the stab...")
        qs_in = []
        q = q_ready
        for p in pos_in:
            T_ee = ee_target(p)
            q, _, _ = inverse_kinematics(T_ee, q)
            ok, pos_err, _ = check_solution(T_ee, q)
            if not ok:
                raise SystemExit(f"IK failed at tip {np.round(p, 3)} m ({pos_err:.1f} mm off). Not moving.")
            if robot.check_safety(q) is not None:
                raise SystemExit(f"Unsafe pose at tip {np.round(p, 3)} m. Not moving.")
            if np.max(np.abs(q - (qs_in[-1] if qs_in else q_ready))) > MAX_STEP_JUMP:
                raise SystemExit("Joint jump between steps too large (near a singularity?). Not moving.")
            qs_in.append(q)

        # Full sequence: in, hold at the target, back out along the same line.
        n_hold = int(HOLD_AT_TARGET / DT)
        qs = qs_in + [qs_in[-1]] * n_hold + qs_in[::-1]
        pos = np.vstack([pos_in, np.repeat(pos_in[-1:], n_hold, axis=0), pos_in[::-1]])
        vel = np.vstack([vel_in, np.zeros((n_hold, 3)), -vel_in[::-1]])
        t = np.arange(len(qs)) * DT

        # Check the commanded joints really keep the tip on the line, blade along d.
        line_err = max(np.linalg.norm(np.cross(tip_pose(qq, T_ee_tip)[:3, 3] / 1000.0 - ready, d))
                       for qq in qs_in)
        axis_err = max(np.degrees(np.arccos(np.clip(tip_pose(qq, T_ee_tip)[:3, 2] @ d, -1, 1)))
                       for qq in qs_in)
        print(f"Largest tip deviation from the stab line: {line_err * 1000:.2f} mm")
        print(f"Largest blade angle from the stab line:   {axis_err:.3f} deg")
        print(f"Stab: {times[-1]:.2f} s in, {HOLD_AT_TARGET:.1f} s hold, {times[-1]:.2f} s out")

        input("\nPress Enter to move to the ready pose, blade aimed at the target (hand on the e-stop)")
        robot.set_joint_targets(q_ready, speed=0.3, wait=True)

        input("Press Enter to stab")
        next_tick = time.perf_counter()
        for qq in qs:
            robot.servo_joints(qq)
            next_tick += DT
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
        time.sleep(0.3)
        robot.stop()

        q_end = np.array(robot.joint_values, dtype=float)
        print(f"Final tip position (m): {np.round(tip_pose(q_end, T_ee_tip)[:3, 3] / 1000.0, 3)}"
              f"  (ready pose was {np.round(ready, 3)})")

    # Commanded tip position and velocity against time.
    dist = (pos - ready) @ d
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
    ax1.plot(t, pos, label=["x", "y", "z"])
    ax1.set_ylabel("tip position (m)")
    ax2.plot(t, dist, "k")
    ax2.axhline(STAB_DEPTH, color="r", ls=":", label="target")
    ax2.set_ylabel("distance along blade (m)")
    ax3.plot(t, vel, label=["vx", "vy", "vz"])
    ax3.plot(t, vel @ d, "k--", label="speed along blade")
    ax3.set_ylabel("tip velocity (m/s)")
    ax3.set_xlabel("time (s)")
    ax1.set_title("Stab: commanded tip motion")
    for ax in (ax1, ax2, ax3):
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig("stab.png")
    plt.show()


if __name__ == "__main__":
    main()
