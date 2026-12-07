import json
import time
import numpy as np
from xarm7_lib import Robot
from libcapstone import LightsaberDetector

saber_color = "green"
min_points = 12
num_points = 25
max_rejects = 3
max_jump = 0.15
min_spread = 0.2

def wait_for_saber(detector):
    print("Show lightsaber in front of camera \n")
    while (detector.query(saber_color) is None):
        time.sleep(0.05)
    print("Lightsaber detected \n")

def record_sweep(detector):
    # clear previous plane 
    detector.draw_plane(None)
    wait_for_saber(detector)
    input("Press Enter, then sweep the tip across your plane")

    points = []
    last = None
    prev = None
    rejects = 0
    start = time.monotonic()

    while len(points) < num_points and time.monotonic() - start < 8.0:
        ends = detector.query(saber_color, max_age = 0.2)
        
        if ends is None or (last is not None and np.array_equal(ends, last)):
            time.sleep(0.02)
            continue
        last = ends
        
        tip = ends[0]
        if prev is not None and (np.linalg.norm(ends[1] - prev) < np.linalg.norm(tip - prev)):
            tip = ends[1]

        if prev is not None and (np.linalg.norm(tip - prev) > max_jump):
            rejects += 1
            if rejects < max_rejects:
                continue
        
        rejects = 0
        points.append(tip)
        prev = tip
    
    print(f"\n Recorded {len(points)} points")
    return np.array(points)

def fit_plane(points, camera_pos):
    centroid = np.mean(points, axis=0)
    U, S, Vt = np.linalg.svd(points - centroid, full_matrices=False)
    n = Vt[-1]

    if n @ (camera_pos - centroid) < 0:
        n = -n 

    offset = n @ centroid
    rms = S[2] / np.sqrt(len(points))
    return n, offset, centroid, S, rms

detector = LightsaberDetector()
with Robot() as robot: 
    robot.register_visualizer(detector)

    camera_pos = detector.handeye.camera_position

    while True: 
        points = record_sweep(detector)
        if len(points) < min_points:
            print("Too few points\n")
            continue

        n, offset, centroid, S, rms = fit_plane(points, camera_pos)
        if S[1] / S[0] < min_spread:
            print("points are on one line, try again\n")
            continue

        print("\nPlane  n · x = d  in the robot base frame (meters):")
        print(f"  n = {np.round(n, 4)}")
        print(f"  d = n · c = {offset:.4f}")
        print(f"  [{n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f}] · x = {offset:.3f}")
        print(f"  {n[0]:+.3f} x {n[1]:+.3f} y {n[2]:+.3f} z = {offset:.3f}")

        radius = np.max(np.linalg.norm(points - centroid, axis=1))
        plane_size = np.maximum(0.3, 2.2 * radius)
        detector.draw_plane((n[0], n[1], n[2], -offset),
                            center = centroid, size = plane_size, color = 0x3080FF)
        
        with open("plane.json", "w") as f:
            json.dump({"n": n.tolist(), "d": float(offset), "centroid": centroid.tolist()}, f, indent=2)
        print("Saved plane.json")

        
        input("\nPlane drawn. Press Enter to sweep again ")