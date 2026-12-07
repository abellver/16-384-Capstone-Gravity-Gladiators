import json
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from xarm7_lib import Robot

from IKGradientDescent import inverse_kinematics, check_solution, rotation_error
from saber_transform import load_transform, tip_pose, ee_pose_for_tip
from milestone2_saber import rotation_between, SPEED 

MAX_W = 0.15
MAX_ALPHA = 0.15
POLAR = (5.0, 50.0)
AZIMUTH = (-25.0, 25.0)
TIME_STEP = 0.01
START = [0.0, -0.5, 0.0, 0.8, 0.0, 1.3, 0.0]

# trapezoidal velocity profile
def trapezoid(L, max_vel, max_acc, time_step):
    t_acc = max_vel / max_acc
    t_cruise = (L - max_vel * t_acc) / max_vel
    assert t_cruise >= 0, "cruise time too short to reach MAX_VEL"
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

with open("plane.json") as f:
    plane = json.load(f)
n = np.array(plane["n"])
c = np.array(plane["centroid"])
T_ee_tip = load_transform()

if n @ c < 0:
    n = -n

e1 = np.cross(n, [0.0, 0.0, 1.0])
e1 /= np.linalg.norm(e1)
e2 = np.cross(n, e1)

def axis_direction(polar, azimuth):
    th, ph = np.radians(polar), np.radians(azimuth)
    return np.cos(th) * n + np.sin(th) * (np.cos(ph) * e1 + np.sin(ph) * e2)

def axis_angles(b):
    polar = np.degrees(np.arccos(np.clip(b @ n, -1.0, 1.0)))
    azimuth = np.degrees(np.arctan2(b @ e2, b @ e1))
    return polar, azimuth

b0 = axis_direction(POLAR[0], AZIMUTH[0])
b1 = axis_direction(POLAR[1], AZIMUTH[1])

with Robot() as robot:
    # drive to the same start pose as flourish.py first
    input("Press Enter to move to the start pose (hand on the e-stop)")
    robot.set_joint_targets(START, speed=SPEED, wait=True)
    
    q = np.array(robot.joint_values, dtype=float)

    # sabers current orientation
    R_now = tip_pose(q, T_ee_tip)[:3, :3]

    R0 = rotation_between(R_now[:, 2], b0) @ R_now
    R1 = rotation_between(b0, b1) @ R0
    print("start: polar %.0f, azimuth %.0f deg" % axis_angles(R0[:, 2]))
    print("end:   polar %.0f, azimuth %.0f deg" % axis_angles(R1[:, 2]))

    rotvec = rotation_error(R1, R0)
    angle = np.linalg.norm(rotvec)
    axis = rotvec / angle
    times, s, sdot = trapezoid(angle, MAX_W, MAX_ALPHA, TIME_STEP)
    omega = np.outer(sdot, axis)

    print("Solving IK")
    qs, polar, azimuth = [], [], []
    for angle_so_far in s:
        R = Rotation.from_rotvec(angle_so_far * axis).as_matrix() @ R0
        T_tip = np.eye(4)
        T_tip[:3, :3] = R
        # convert units to mimeters
        T_tip[:3, 3] = c * 1000.0
        T_ee = ee_pose_for_tip(T_tip, T_ee_tip)
        
        q, _, _ = inverse_kinematics(T_ee, q)
        ok, position_error, _ = check_solution(T_ee, q)
        if not ok:
            # retry the failed IK step, starting from where it got to
            q, _, _ = inverse_kinematics(T_ee, q, max_iters=30000)
            ok, position_error, _ = check_solution(T_ee, q)
        if not ok:
            raise SystemExit(f"IK failed {np.degrees(angle_so_far):.0f} deg into the swing "
                             f"({position_error:.1f} mm off). Not moving.")
        # joint jump check: neighbouring steps should be almost the same joints
        if qs and np.max(np.abs(q - qs[-1])) > 0.02:
            raise SystemExit(f"IK jumped to a different arm configuration "
                             f"{np.degrees(angle_so_far):.0f} deg into the swing. Not moving.")
        qs.append(q)
        p_ang, a_ang = axis_angles(R[:, 2])
        polar.append(p_ang)
        azimuth.append(a_ang)

    input("Press Enter to move to start orientation")
    robot.set_joint_targets(qs[0], speed=0.3, wait=True)

    input("Press Enter to swing the saber")
    for q in qs:
        robot.servo_joints(q)
        time.sleep(TIME_STEP)
    robot.stop()

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
ax1.plot(times, polar, label="polar")
ax1.plot(times, azimuth, label="azimuth")
ax2.plot(times, omega, label=["wx", "wy", "wz"])
ax2.plot(times, sdot, "k--", label="angular speed")
ax1.set_ylabel("saber axis angle (deg)")
ax2.set_ylabel("angular velocity (rad/s)")
ax2.set_xlabel("time (s)")
ax1.set_title(f"Tip fixed at {np.round(c, 3)} m")
ax1.legend()
ax2.legend()
fig.savefig("slerp_motion.png")
plt.show()
