import os
import time
import numpy as np
import matplotlib.pyplot as plt
from xarm7_lib import Robot

from IKGradientDescent import inverse_kinematics, check_solution
from saber_transform import load_transform, tip_pose, ee_pose_for_tip
from milestone2_saber import rotation_between

stab_depth = 0.15       # m, how far the tip travels along the blade
max_vel = 0.12          # m/s, cruise speed of the tip
max_acc = 0.40          # m/s^2, ramp up / ramp down rate
dt = 0.01               # s, servo period (100 Hz)
hold_at_target = 0.6    # s, pause with the tip at the target before retracting
max_step_jump = 0.02    # rad, largest allowed joint change between two servo setpoints

# Where the stab happens, fixed in the robot's base frame (no plane needed).
# The tip starts at stab_ready and moves stab_depth along a level direction turned
# stab_yaw degrees from straight ahead (+x) towards +y. Angled across the front of the
# robot, the arm stays well inside the safety box at both ends of the stab.
stab_ready = np.array([0.52, -0.12, 0.28])   # m, tip position before the stab
stab_yaw = 45.0                              # deg, 0 = straight ahead, away from the base

# Known-good arm pose to plan from and start at: the updated flourish start pose
# (J2 -0.4, J6 1.2), which keeps the arm clear of the box's back wall.
safe_start = np.array([0.0, -0.4, 0.0, 0.8, 0.0, 1.2, 0.0])

# Extra IK starting guesses near safe_start, tried in order if safe_start itself gives an
# unsafe solution (J2 = shoulder forward, J4 = elbow bend, J6 = wrist).
seed_offsets = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.3, 0.0, 0.4, 0.0, -0.3, 0.0],
]

real_arm = bool(os.environ.get("ROBOT_IP", "").strip())


# Trapezoidal profile over distance L. If L is too short to reach max_vel, it falls
# back to a triangle profile instead of failing. (parry.py imports this from here.)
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


# Gripper-to-tip transform
def load_inputs():
    try:
        T_ee_tip = load_transform()
    except FileNotFoundError as e:
        if real_arm:
            raise SystemExit(f"{e.filename} is missing. Run the gripper-to-tip calibration "
                             f"(milestone2_saber.py) first.")
        print("Simulator: T_ee_tip.json not found, using demo values.")
        T_ee_tip = np.eye(4)                     # demo saber: blade along ee x, 315 mm
        T_ee_tip[:3, 0], T_ee_tip[:3, 1], T_ee_tip[:3, 2] = [0, 0, -1], [0, 1, 0], [1, 0, 0]
        T_ee_tip[:3, 3] = [315.0, 0.0, 0.0]
    return T_ee_tip


# Plans one stab with the tip pulled back `travel` m from the target, starting IK from `seed`.
# Returns the plan, or (None, reason) if any check fails. Nothing moves here.
def plan_stab(robot, seed, R_tip, T_ee_tip, target, d, travel):
    def ee_target(p_m):
        T_tip = np.eye(4)
        T_tip[:3, :3] = R_tip
        T_tip[:3, 3] = p_m * 1000.0              # m -> mm
        return ee_pose_for_tip(T_tip, T_ee_tip)

    ready = target - travel * d
    T_ready = ee_target(ready)
    q_ready, _, _ = inverse_kinematics(T_ready, seed)
    ok, pos_err, _ = check_solution(T_ready, q_ready)
    if not ok:
        return None, f"IK can't reach the ready pose ({pos_err:.1f} mm off)"
    violation = robot.check_safety(q_ready)
    if violation is not None:
        return None, f"ready pose not safe: {violation}"
    violation, _ = robot.guard.check_path(safe_start, q_ready)
    if violation is not None:
        return None, f"move from the start pose to the ready pose not safe: {violation}"

    times, s, sdot = trapezoid(travel, max_vel, max_acc, dt)
    pos_in = ready + np.outer(s, d)
    vel_in = np.outer(sdot, d)

    qs_in = []
    q = q_ready
    for p in pos_in:
        T_ee = ee_target(p)
        q, _, _ = inverse_kinematics(T_ee, q)
        ok, pos_err, _ = check_solution(T_ee, q)
        if not ok:
            return None, f"IK failed at tip {np.round(p, 3)} m ({pos_err:.1f} mm off)"
        violation = robot.check_safety(q)
        if violation is not None:
            return None, f"unsafe at tip {np.round(p, 3)} m: {violation}"
        if np.max(np.abs(q - (qs_in[-1] if qs_in else q_ready))) > max_step_jump:
            return None, "joint jump between steps too large (near a singularity?)"
        qs_in.append(q)

    return dict(ready=ready, q_ready=q_ready, qs_in=qs_in, pos_in=pos_in, vel_in=vel_in,
                times=times, travel=travel), None


def main():
    T_ee_tip = load_inputs()

    # Stab direction: level, stab_yaw degrees from straight ahead
    yaw = np.radians(stab_yaw)
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    target = stab_ready + stab_depth * d
    travel = stab_depth
    print(f"Ready tip position (m): {np.round(stab_ready, 3)}")
    print(f"Target (m):             {np.round(target, 3)}  ({travel:.2f} m along the blade)")

    with Robot() as robot:
        q_now = np.array(robot.joint_values, dtype=float)

        # Blade orientation as seen from safe_start, turned by the smallest rotation to
        # point along d. Held constant, so the tip moves along the blade's own axis.
        R_start = tip_pose(safe_start, T_ee_tip)[:3, :3]
        R_tip = rotation_between(R_start[:, 2], d) @ R_start

        print("Planning the stab from the flourish start pose...")
        plan, reason = None, None
        for off in seed_offsets:
            plan, reason = plan_stab(robot, safe_start + np.array(off), R_tip,
                                     T_ee_tip, target, d, travel)
            if plan is not None:
                break
        if plan is None:
            raise SystemExit(f"No safe stab found ({reason}). Move stab_ready or lower "
                             f"stab_depth. Not moving.")

        ready, q_ready, qs_in = plan["ready"], plan["q_ready"], plan["qs_in"]
        pos_in, vel_in, times, travel = plan["pos_in"], plan["vel_in"], plan["times"], plan["travel"]
        print("Ready joint angles (rad):", np.round(q_ready, 3))

        # Getting to safe_start from wherever the arm is now must be safe too.
        at_start = np.max(np.abs(q_now - safe_start)) < 0.05
        if not at_start:
            violation, _ = robot.guard.check_path(q_now, safe_start)
            if violation is not None:
                raise SystemExit(f"Can't move straight to the start pose from here ({violation}). "
                                 f"Move the arm to the flourish start pose first. Not moving.")

        # Full sequence: in, hold at the target, back out along the same line.
        n_hold = int(hold_at_target / dt)
        qs = qs_in + [qs_in[-1]] * n_hold + qs_in[::-1]
        pos = np.vstack([pos_in, np.repeat(pos_in[-1:], n_hold, axis=0), pos_in[::-1]])
        vel = np.vstack([vel_in, np.zeros((n_hold, 3)), -vel_in[::-1]])
        t = np.arange(len(qs)) * dt

        line_err = max(np.linalg.norm(np.cross(tip_pose(qq, T_ee_tip)[:3, 3] / 1000.0 - ready, d))
                       for qq in qs_in)
        axis_err = max(np.degrees(np.arccos(np.clip(tip_pose(qq, T_ee_tip)[:3, 2] @ d, -1, 1)))
                       for qq in qs_in)
        print(f"Largest tip deviation from the stab line: {line_err * 1000:.2f} mm")
        print(f"Largest blade angle from the stab line:   {axis_err:.3f} deg")
        print(f"Stab: {times[-1]:.2f} s in, {hold_at_target:.1f} s hold, {times[-1]:.2f} s out")

        if not at_start:
            input("\nPress Enter to move to the start pose (same as the flourish start, hand on the e-stop)")
            robot.set_joint_targets(safe_start, speed=0.3, wait=True)

        input("\nPress Enter to move to the ready pose, blade aimed at the target (hand on the e-stop)")
        robot.set_joint_targets(q_ready, speed=0.3, wait=True)

        input("Press Enter to stab")
        next_tick = time.perf_counter()
        for qq in qs:
            robot.servo_joints(qq)
            next_tick += dt
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
        time.sleep(0.3)
        robot.stop()

        q_end = np.array(robot.joint_values, dtype=float)
        print(f"Final tip position (m): {np.round(tip_pose(q_end, T_ee_tip)[:3, 3] / 1000.0, 3)}"
              f"  (ready pose was {np.round(ready, 3)})")

    dist = (pos - ready) @ d
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
    ax1.plot(t, pos, label=["x", "y", "z"])
    ax1.set_ylabel("tip position (m)")
    ax2.plot(t, dist, "k")
    ax2.axhline(travel, color="r", ls=":", label="target")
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
    