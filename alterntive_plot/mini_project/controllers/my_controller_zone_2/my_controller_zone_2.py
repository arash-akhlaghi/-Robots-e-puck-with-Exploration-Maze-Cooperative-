from controller import Robot, Keyboard
import math
import matplotlib.pyplot as plt
from scipy.spatial import KDTree
import numpy as np


MAX_SPEED = 6.28
ACCELERATION = 0.5
TURN_RATIO = 1
POINT_MERGE_THRESHOLD = 0.05  # Increased to 5cm to reduce overlap
INTRA_SCAN_THRESHOLD = 0.02   # New threshold for filtering points within the same scan


def clamp(val, min_val, max_val):
    return max(min(val, max_val), min_val)

def get_heading(compass_values):
    heading = math.atan2(compass_values[0], compass_values[1])
    if heading < 0:
        heading += 2 * math.pi
    return heading

def rotate_point(x, y, angle):
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return x * sin_a + y * cos_a, -x * cos_a + y * sin_a

def transform_lidar_scan(ranges, fov, robot_pose):
    robot_x, robot_y, heading = robot_pose
    num_points = len(ranges)
    angle_inc = fov / (num_points - 1)
    points = []
    for i, dist in enumerate(ranges):
        if not math.isfinite(dist) or dist < 0.05 or dist > 2.0:  # Added max distance filter
            continue
        angle_local = -fov / 2 + i * angle_inc
        x_local = dist * math.sin(angle_local)
        y_local = dist * math.cos(angle_local)
        x_global, y_global = rotate_point(x_local, y_local, heading)
        x_global -= relative_x
        y_global -= relative_y
        points.append((x_global, y_global))
    return points

def merge_close_points(points, threshold=POINT_MERGE_THRESHOLD):
    if not points:
        return []
    points_np = np.array(points)
    tree = KDTree(points_np)
    visited = set()
    merged_points = []
    for i, point in enumerate(points_np):
        if i in visited:
            continue
        neighbors = tree.query_ball_point(point, threshold)
        cluster = points_np[neighbors]
        centroid = np.mean(cluster, axis=0)
        merged_points.append(tuple(centroid))
        visited.update(neighbors)
    return merged_points

def filter_intra_scan_points(points, threshold=INTRA_SCAN_THRESHOLD):
    """Filter points within the same scan to prevent intra-scan overlap."""
    if not points:
        return []
    points_np = np.array(points)
    tree = KDTree(points_np)
    filtered_points = []
    visited = set()
    for i, point in enumerate(points_np):
        if i in visited:
            continue
        neighbors = tree.query_ball_point(point, threshold)
        if len(neighbors) > 1:
            cluster = points_np[neighbors]
            centroid = np.mean(cluster, axis=0)
            filtered_points.append(tuple(centroid))
            visited.update(neighbors)
        else:
            filtered_points.append(tuple(point))
            visited.add(i)
    return filtered_points


robot = Robot()
timestep = int(robot.getBasicTimeStep())

keyboard = Keyboard()
keyboard.enable(timestep)

left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

lidar = robot.getDevice('Hokuyo URG-04LX')
lidar.enable(timestep)
lidar.enablePointCloud()
fov = lidar.getFov()

compass = robot.getDevice('compass')
compass.enable(timestep)
initial_heading = None

gps = robot.getDevice('gps')
gps.enable(timestep)
initial_gps = None

forward_speed = 0.0
turn_speed = 0.0

map_points = []
kdtree = None


plt.ion()
fig, ax = plt.subplots(figsize=(8, 8))


while robot.step(timestep) != -1:
    # دریافت داده‌ها
    ranges = lidar.getRangeImage()
    compass_vals = compass.getValues()
    raw_heading = get_heading(compass_vals)
    gps_values = gps.getValues()

    if initial_gps is None:
        initial_gps = (gps_values[0], gps_values[1])
    if initial_heading is None:
        initial_heading = raw_heading

    relative_x = gps_values[0] - initial_gps[0]
    relative_y = gps_values[1] - initial_gps[1]
    print(initial_heading)
    heading = raw_heading - 3.139309340651781
    if heading < 0:
        heading += 2 * math.pi
    elif heading >= 2 * math.pi:
       heading -= 2 * math.pi

    robot_pose = (relative_x, relative_y, heading)

    new_points = transform_lidar_scan(ranges, fov, robot_pose)

    new_points = filter_intra_scan_points(new_points, INTRA_SCAN_THRESHOLD)

    if kdtree is not None and len(map_points) > 0:
        filtered_points = []
        for pt in new_points:
            dist, _ = kdtree.query(pt)
            if dist > POINT_MERGE_THRESHOLD:
                filtered_points.append(pt)
        new_points = filtered_points

    map_points.extend(new_points)

    ax.clear()
    if map_points:
        xs, ys = zip(*map_points)
        ax.scatter(xs, ys, s=2, c='blue', label='Mapped Points', alpha=0.6)

    ax.set_title("SLAM Map")
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect('equal')
    ax.legend()
    plt.pause(0.001)


    key = keyboard.getKey()
    if key == Keyboard.UP:
        forward_speed = clamp(forward_speed + ACCELERATION, -MAX_SPEED, MAX_SPEED)
    elif key == Keyboard.DOWN:
        forward_speed = clamp(forward_speed - ACCELERATION, -MAX_SPEED, MAX_SPEED)
    else:
        forward_speed *= 0.95

    if key == Keyboard.RIGHT:
        turn_speed = clamp(turn_speed + ACCELERATION, -MAX_SPEED * TURN_RATIO, MAX_SPEED * TURN_RATIO)
    elif key == Keyboard.LEFT:
        turn_speed = clamp(turn_speed - ACCELERATION, -MAX_SPEED * TURN_RATIO, MAX_SPEED * TURN_RATIO)
    else:
        turn_speed *= 0.9

    left_motor.setVelocity(clamp(forward_speed + turn_speed, -MAX_SPEED, MAX_SPEED))
    right_motor.setVelocity(clamp(forward_speed - turn_speed, -MAX_SPEED, MAX_SPEED))


plt.ioff()
plt.show()