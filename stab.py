import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from xarm7_lib import Robot

from IKGradientDescent import inverse_kinematics, check_solution
from saber_transform import load_transform, tip_pose, ee_pose_for_tip
from milestone2_saber import rotation_between
from linear_motion import trapezoid

stab_depth = 0.15       # m, stab length without any backoff
ready_backoff = 0.0    # m, extra pull-back of the ready pose along the blade, toward the robot,
                        #    to leave room in front for parrying. 0 = old ready pose.
max_vel = 0.12          # m/s, cruise speed of the tip
max_acc = 0.40          # m/s^2, ramp up / ramp down rate
dt = 0.01               # s, servo period (100 Hz)
hold_at_target = 0.6    # s, pause with the tip at the target before retracting
target_offset = (0.0, 0.0)   # m, move the target within the plane from the centroid (along e1, e2)
max_step_jump = 0.02    # rad, largest allowed joint change between two servo setpoints
max_shift = 0.30        # m, furthest the stab line may be moved away from the robot (past the plane)
shift_step = 0.025      # m, step size for that shift. The target starts on the plane; if the
                        #    ready pose is unsafe (arm folded too close to the base), the whole
                        #    stab line moves away from the robot by this much and is re-checked.

# Known-good arm pose to plan from and start at: the same pose flourish.py starts from
# (FLOURISH_START), which line and slerp already run safely from. Stab solves its IK from
# here so it finds the same comfortable "elbow up" solution, not one leaning back past x_min.
safe_start = np.array([0.0, -0.5, 0.0, 0.8, 0.0, 1.3, 0.0])

# Extra IK starting guesses near safe_start, tried in order if safe_start itself gives an
# unsafe solution (J2 = shoulder forward, J4 = elbow bend, J6 = wrist).
seed_offsets = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.3, 0.0, 0.4, 0.0, -0.3, 0.0],
]

real_arm = bool(os.environ.get("ROBOT_IP", "").strip())




# Plane and gripper-to-tip transform
def load_inputs():
    try:
        with open("plane.json") as f:
            plane = json.load(f)
        n, c = np.array(plane["n"], float), np.array(plane["centroid"], float)
        T_ee_tip = load_transform()
    except FileNotFoundError as e:
        if real_arm:
            raise SystemExit(f"{e.filename} is missing. Run the plane calibration and "
                             f"the gripper-to-tip calibration first.")
        print("Simulator: plane.json / T_ee_tip.json not found, using demo values.")
        n, c = np.array([1.0, 0.0, 0.0]), np.array([0.95, 0.05, 0.35])
        T_ee_tip = np.eye(4)                     # demo saber: blade along ee x, 500 mm
        T_ee_tip[:3, 0], T_ee_tip[:3, 1], T_ee_tip[:3, 2] = [0, 0, -1], [0, 1, 0], [1, 0, 0]
        T_ee_tip[:3, 3] = [500.0, 0.0, 0.0]
    return n / np.linalg.norm(n), c, T_ee_tip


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
    n, c, T_ee_tip = load_inputs()

    if n @ c < 0:
        n = -n
    d = n

    e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    on_plane = c + target_offset[0] * e1 + target_offset[1] * e2  # the plane's centroid
    travel = stab_depth + ready_backoff                           # full distance the tip travels
    print(f"Plane centroid (m): {np.round(on_plane, 3)}")

    # Shifts of the whole stab line away from the robot, smallest first: 0 keeps the target
    # on the plane. A bigger shift puts the ready pose (and the arm) further from the base.
    shifts = np.arange(0.0, max_shift + 1e-9, shift_step)

    with Robot() as robot:
        q_now = np.array(robot.joint_values, dtype=float)

        # Blade orientation as seen from safe_start, turned by the smallest rotation to
        # point along d. Held constant, so the tip moves along the blade's own axis.
        R_start = tip_pose(safe_start, T_ee_tip)[:3, :3]
        R_tip = rotation_between(R_start[:, 2], d) @ R_start

        print("Planning the stab from the flourish start pose...")
        plan, last_reason = None, None
        for shift in shifts:
            target = on_plane + shift * d
            for off in seed_offsets:
                plan, reason = plan_stab(robot, safe_start + np.array(off), R_tip,
                                         T_ee_tip, target, d, travel)
                if plan is not None:
                    break
                last_reason = reason
            if plan is not None:
                break
            print(f"  target {shift:.3f} m past the plane: no safe plan ({last_reason})")
        if plan is None:
            raise SystemExit(f"No safe stab found up to {max_shift} m past the plane. Last problem: "
                             f"{last_reason}. Re-sweep the plane, or lower stab_depth. Not moving.")

        ready, q_ready, qs_in = plan["ready"], plan["q_ready"], plan["qs_in"]
        pos_in, vel_in, times, travel = plan["pos_in"], plan["vel_in"], plan["times"], plan["travel"]
        print(f"Target (m): {np.round(target, 3)}  ({shift:.3f} m past the plane, away from the robot)")
        print(f"Ready tip position (m): {np.round(ready, 3)}  ({travel:.3f} m back from the target)")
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
