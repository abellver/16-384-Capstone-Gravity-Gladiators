import json
import time
import importlib
import numpy as np
import matplotlib.pyplot as plt
from xarm7_lib import Robot

from IKGradientDescent import inverse_kinematics, check_solution
from saber_transform import load_transform, tip_pose, ee_pose_for_tip
from milestone2_saber import rotation_between, SPEED

LINE_LENGTH = 0.35
MAX_VEL = 0.05
MAX_ACC = 0.05
TIME_STEP = 0.01
START = [0.0, -0.5, 0.0, 0.8, 0.0, 1.3, 0.0]

# Shared trapezoidal velocity profile, used by linear_motion, slerp_motion, stab and parry.
# Returns times, distance s(t) and speed sdot(t) over a total distance L.
# If L is too short to reach max_vel, it becomes a triangle profile (peak speed sqrt(L*max_acc)).
def trapezoid(L, max_vel, max_acc, time_step):
    if L <= max_vel ** 2 / max_acc:
        max_vel = np.sqrt(L * max_acc)
    t_acc = max_vel / max_acc
    t_cruise = (L - max_vel * t_acc) / max_vel
    T = 2 * t_acc + t_cruise

    times = np.append(np.arange(0.0, T, time_step), T)
    s, sdot = [], []
    for t in times:
        if t < t_acc:
            # accelerating
            s.append(0.5 * max_acc * t ** 2)
            sdot.append(max_acc * t)
        elif t < t_acc + t_cruise:                  
            # cruising
            s.append(0.5 * max_acc * t_acc ** 2 + max_vel * (t - t_acc))
            sdot.append(max_vel)
        else:
            # deccelerating
            s.append(L - 0.5 * max_acc * (T - t) ** 2)
            sdot.append(max_acc * (T - t))
    return times, np.array(s), np.array(sdot)

# Everything below runs only with  python linear_motion.py,
# not when another file imports trapezoid from here.
def main():
    with open("plane.json") as f:
        plane = json.load(f)
    n = np.array(plane["n"])
    c = np.array(plane["centroid"])
    T_ee_tip = load_transform()

    # Two points on the plane => a horizontal line through the centroid
    # u is perpendicular to n, so every point c + k*u is on the plane
    u = np.cross(n, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    p0 = c - 0.5 * LINE_LENGTH * u
    p1 = c + 0.5 * LINE_LENGTH * u
    print(f"Line from {np.round(p0, 3)} to {np.round(p1, 3)} m")

    times, s, sdot = trapezoid(LINE_LENGTH, MAX_VEL, MAX_ACC, TIME_STEP)
    position = p0 + np.outer(s, u)
    velocity = np.outer(sdot, u)

    with Robot() as robot:
        # drive to the same start pose as flourish.py first
        input("Press Enter to move to the start pose (hand on the e-stop)")
        robot.set_joint_targets(START, speed=SPEED, wait=True)
    
        q = np.array(robot.joint_values, dtype=float)

        # sabers current orientation
        R_now = tip_pose(q, T_ee_tip)[:3, :3]
        toward = np.array([c[0], c[1], 0.0]) / np.linalg.norm(c[:2])
        # orientation during the line
        R_tip = rotation_between(R_now[:, 2], toward) @ R_now

        print("Solving IK")
        qs = []
        for p in position:
            T_tip = np.eye(4)
            T_tip[:3, :3] = R_tip
            # convert units to meters
            T_tip[:3, 3] = p * 1000.0 
            T_ee = ee_pose_for_tip(T_tip, T_ee_tip)
            q, _, _ = inverse_kinematics(T_ee, q)
            ok, position_error, _ = check_solution(T_ee, q)
            if not ok:
                raise SystemExit(f"IK failed at tip {np.round(p, 3)} m "
                                 f"({position_error:.1f} mm off). Not moving.")
            qs.append(q)

        qs = qs + qs[::-1]
        position = np.vstack([position, position[::-1]])
        velocity = np.vstack([velocity, -velocity[::-1]])
        t = np.arange(len(qs)) * TIME_STEP

        input("Press Enter to go to start of the line")
        robot.set_joint_targets(qs[0], speed=0.3, wait=True)

        input("Press Enter to draw the horizontal line")
        for q in qs:
            robot.servo_joints(q)
            time.sleep(TIME_STEP)
        robot.stop()

    # Plot the commanded tip position and velocity against time
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(t, position, label=["x", "y", "z"])
    ax2.plot(t, velocity, label=["vx", "vy", "vz"])
    ax2.plot(t, np.linalg.norm(velocity, axis=1), "k--", label="speed")
    ax1.set_ylabel("tip position (m)")
    ax2.set_ylabel("tip velocity (m/s)")
    ax2.set_xlabel("time (s)")
    ax1.legend()
    ax2.legend()
    fig.savefig("linear_motion.png")
    plt.show()


if __name__ == "__main__":
    main()
