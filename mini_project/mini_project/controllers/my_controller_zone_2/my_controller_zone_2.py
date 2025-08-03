import numpy as np
from math import floor
from scipy.ndimage import median_filter, gaussian_filter
import matplotlib.pyplot as plt
import math
import heapq
from collections import deque
from controller import Robot, Keyboard

robot = Robot()
timestep = int(robot.getBasicTimeStep())

# Devices
receiver = robot.getDevice('receiver')
receiver.enable(timestep)

gps = robot.getDevice('gps')
gps.enable(timestep)
compass = robot.getDevice('compass')
compass.enable(timestep)
lidar = robot.getDevice('Hokuyo URG-04LX')
lidar.enable(timestep)
lidar.enablePointCloud()

# Ground sensors
gs = [robot.getDevice(f'gs{i}') for i in range(3)]
for sensor in gs:
    sensor.enable(timestep)

# LEDs
leds = [robot.getDevice(f'led{i}') for i in range(8)]

keyboard = robot.getKeyboard()
keyboard.enable(timestep)

left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

# gs parameters
RED_THRESHOLD = 900
BLUE_THRESHOLD = 600
red_tile_detected = False
blue_tile_found = False
blue_tile_seen = False
blue_tile_border_y = None

# Parameters
MAP_SIZE_METERS = 10.0
CELL_SIZE = 0.05
GRID_SIZE = int(MAP_SIZE_METERS / CELL_SIZE)

# Bayesian parameters
P_OCCUPIED = 0.85
P_FREE = 0.3
P0 = 0.35
LO_OCCUPIED = np.log(P_OCCUPIED / (1 - P_OCCUPIED))
LO_FREE = np.log(P_FREE / (1 - P_FREE))
LO_PRIOR = np.log(P0 / (1 - P0))
LO_MAX = 4.0
LO_MIN = -4.0

log_odds_grid = np.full((GRID_SIZE, GRID_SIZE), LO_PRIOR)

MAX_SPEED = 6.28

# Pure Pursuit parameters
LOOKAHEAD_DISTANCE = 0.1
ROBOT_SPEED = 2
WHEEL_BASE = 1.0

# Stuck detection parameters
STUCK_THRESHOLD = 0.05
STUCK_DURATION = 2.0
stuck_start_time = None
stuck_position = None
is_stuck = False
switch_position = None  # Store position where switch to wall-following occurs

# ---------------- Utility Functions ---------------- #
def world_to_grid(x, y):
    gx = int(floor((x + MAP_SIZE_METERS / 2) / CELL_SIZE))
    gy = int(floor((y + MAP_SIZE_METERS / 2) / CELL_SIZE))
    return gx, gy

def grid_to_world(gx, gy):
    x = gx * CELL_SIZE - MAP_SIZE_METERS / 2 + CELL_SIZE / 2
    y = gy * CELL_SIZE - MAP_SIZE_METERS / 2 + CELL_SIZE / 2
    return (x, y)

def path_to_waypoints(path):
    return [grid_to_world(px, py) for (px, py) in path]

def get_compass_heading(compass_values):
    rad = math.atan2(compass_values[0], compass_values[1])
    return rad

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
        if not math.isfinite(dist) or dist > 0.8:
            continue
        angle_local = -fov / 2 + i * angle_inc
        x_local = dist * math.sin(angle_local)
        y_local = dist * math.cos(angle_local)
        x_global, y_global = rotate_point(x_local, y_local, heading)
        x_global -= robot_x
        y_global -= robot_y
        points.append((-x_global, -y_global))
    return points

def bresenham(x0, y0, x1, y1):
    cells = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    if dx > dy:
        err = dx / 2.0
        while x != x1:
            cells.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2.0
        while y != y1:
            cells.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
    cells.append((x1, y1))
    return cells

def update_occupancy_grid(robot_pos, lidar_points):
    global log_odds_grid
    gx_robot, gy_robot = world_to_grid(*robot_pos)

    for (x, y) in lidar_points:
        gx_hit, gy_hit = world_to_grid(x, y)
        if 0 <= gx_hit < GRID_SIZE and 0 <= gy_hit < GRID_SIZE:
            free_cells = bresenham(gx_robot, gy_robot, gx_hit, gy_hit)
            for cx, cy in free_cells[:-1]:
                if 0 <= cx < GRID_SIZE and 0 <= cy < GRID_SIZE:
                    if log_odds_grid[cx, cy] < LO_MAX / 2:
                        log_odds_grid[cx, cy] += LO_FREE
            log_odds_grid[gx_hit, gy_hit] += LO_OCCUPIED

    np.clip(log_odds_grid, LO_MIN, LO_MAX, out=log_odds_grid)
   # print(f"Updating occupancy grid in {'wall-following' if not blue_tile_found else 'exploration'} mode with {len(lidar_points)} lidar points.")

def is_free(value):
    prob = 1 - 1 / (1 + np.exp(value))
    return prob < 0.35

def is_unknown(value):
    prob = 1 - 1 / (1 + np.exp(value))
    return (prob >= 0.35) & (prob <= 0.65)

def detect_frontiers(grid, min_frontier_size=2):
    visited = np.zeros_like(grid, dtype=bool)
    frontiers = []

    def bfs_frontier(start):
        queue = deque([start])
        cluster = [start]
        visited[start] = True
        while queue:
            x, y = queue.popleft()
            for nx in range(x-1, x+2):
                for ny in range(y-1, y+2):
                    if (0 <= nx < grid.shape[0] and
                        0 <= ny < grid.shape[1] and
                        not visited[nx, ny] and
                        is_free(grid[nx, ny])):
                        neighbors = grid[nx-1:nx+2, ny-1:ny+2]
                        if np.any(is_unknown(neighbors)):
                            visited[nx, ny] = True
                            queue.append((nx, ny))
                            cluster.append((nx, ny))
        return cluster

    for x in range(1, grid.shape[0]-1):
        for y in range(1, grid.shape[1]-1):
            if blue_tile_border_y is not None and y > blue_tile_border_y:
                continue
            if not visited[x, y] and is_free(grid[x, y]):
                neighbors = grid[x-1:x+2, y-1:y+2]
                if np.any(is_unknown(neighbors)):
                    cluster = bfs_frontier((x, y))
                    if len(cluster) >= min_frontier_size:
                        frontiers.extend(cluster)

    return frontiers

def find_nearest_frontier(robot_pos, frontiers):
    gx, gy = world_to_grid(robot_pos[0], robot_pos[1])
    min_dist = float('inf')
    nearest = None
    for fx, fy in frontiers:
        dist = (fx - gx)**2 + (fy - gy)**2
        if dist < min_dist:
            min_dist = dist
            nearest = (fx, fy)
    return nearest

# ---------- Soft Costmap Inflation ---------- #
def inflate_obstacles_soft(grid, inflation_radius):
    cells = int(math.ceil(inflation_radius / CELL_SIZE))
    inflated_costmap = np.zeros_like(grid, dtype=float)
    occupied = (1 - 1 / (1 + np.exp(grid))) > 0.65

    for x in range(grid.shape[0]):
        for y in range(grid.shape[1]):
            if occupied[x, y]:
                for dx in range(-cells, cells + 1):
                    for dy in range(-cells, cells + 1):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                            dist = math.sqrt(dx**2 + dy**2) * CELL_SIZE
                            if dist <= inflation_radius:
                                inflated_costmap[nx, ny] += max(0, (inflation_radius - dist)**2)
    if inflated_costmap.max() > 0:
        inflated_costmap = inflated_costmap / inflated_costmap.max() * 50.0
    return inflated_costmap

# ---------- A* Pathfinding ---------- #
def astar_path(grid, start, goal, inflation_radius):
    inflated_costmap = inflate_obstacles_soft(grid, inflation_radius)

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def cell_cost(x, y):
        if 0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]:
            prob = 1 - 1 / (1 + np.exp(grid[x, y]))
            if prob > 0.65:
                return float('inf')
            else:
                return 1.0 + inflated_costmap[x, y]
        return float('inf')

    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            neighbor = (current[0]+dx, current[1]+dy)
            cost = cell_cost(*neighbor)
            if cost == float('inf'):
                continue
            tentative_g = g_score[current] + cost
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return []

# ---------- Pure Pursuit Controller ---------- #
def find_lookahead_point(robot_pos, waypoints, lookahead_distance=LOOKAHEAD_DISTANCE):
    x, y = robot_pos[0], robot_pos[1]
    for i in range(len(waypoints)-1):
        segment_start = np.array(waypoints[i])
        segment_end = np.array(waypoints[i+1])
        d = segment_end - segment_start
        f = segment_start - np.array([x, y])
        a = np.dot(d, d)
        b = 2 * np.dot(f, d)
        c = np.dot(f, f) - lookahead_distance ** 2
        discriminant = b**2 - 4*a*c
        if discriminant < 0:
            continue
        discriminant = np.sqrt(discriminant)
        t1 = (-b - discriminant) / (2*a)
        t2 = (-b + discriminant) / (2*a)
        if 0 <= t1 <= 1:
            return segment_start + t1 * d
        if 0 <= t2 <= 1:
            return segment_start + t2 * d
    return waypoints[-1]

# PID parameters
Kp = 19.0
Ki = 0.005
Kd = 4.0
previous_cte = 0
integral_cte = 0

def pure_pursuit_control(robot_pose, lookahead_point, speed=ROBOT_SPEED):
    global previous_cte, integral_cte

    rx, ry, heading = robot_pose
    lx, ly = lookahead_point

    dx = lx - rx
    dy = ly - ry
    cte = math.sin(heading) * dx - math.cos(heading) * dy

    integral_cte += cte
    derivative_cte = cte - previous_cte
    previous_cte = cte

    correction = Kp * cte + Ki * integral_cte + Kd * derivative_cte

    v_left = speed - correction
    v_right = speed + correction

    v_left = max(-MAX_SPEED, min(MAX_SPEED, v_left))
    v_right = max(-MAX_SPEED, min(MAX_SPEED, v_right))

    return v_left, v_right

# ---------- Wall Following Controller ---------- #
def wall_following_control():
    ranges = lidar.getRangeImage()
    front = min(ranges[280:400])
    left = min(ranges[400:520])
    right = min(ranges[160:280])

    base_speed = 0.8
    if front < 0.15:
        left_motor.setVelocity(-base_speed)
        right_motor.setVelocity(base_speed)
    else:
        error = 0.1 - left
        turn = error * 1.5
        left_motor.setVelocity(base_speed - turn)
        right_motor.setVelocity(base_speed + turn)

# ---------- Visualization ---------- #
def visualize_grid_with_robot(grid, robot_pos, frontiers=None, selected_frontier=None, path=None, explored=False):
    plt.clf()
    probs = 1 - 1 / (1 + np.exp(grid))
    image = np.zeros((grid.shape[0], grid.shape[1], 3), dtype=np.uint8)
    image[:, :, :] = [127, 127, 127]
    image[probs > 0.65] = [0, 0, 0]
    image[probs < 0.35] = [255, 255, 255]

    if explored and path:
        for (px, py) in path:
            image[px, py] = [0, 255, 0]
    if explored and frontiers:
        for (fx, fy) in frontiers:
            image[fx, fy] = [255, 0, 0]
    if explored and selected_frontier:
        image[selected_frontier[0], selected_frontier[1]] = [0, 255, 255]
    gx, gy = world_to_grid(robot_pos[0], robot_pos[1])
    if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
        image[gx, gy] = [0, 0, 255]
    plt.imshow(np.transpose(image, (1, 0, 2)), origin='lower')
    plt.pause(0.01)

# ---------------- Main Loop ---------------- #
frame_counter = 0
initial_gps = None
initial_heading = None
plt.ion()
fig = plt.figure()

selected_frontier = None
path_to_frontier = None
waypoints = []
blue_stop_start_time = None
blue_rotation_start_time = None

start_time = robot.getTime()

started = False

while robot.step(timestep) != -1:

    if receiver.getQueueLength() > 0:
        message = receiver.getString()
        receiver.nextPacket()
        print(f"recieved: {message}")
        if message.strip().upper() == "START":
            started = True

    if not started:
        left_motor.setVelocity(0)
        right_motor.setVelocity(0)
        continue

    current_time = robot.getTime()
    gs_vals = [sensor.getValue() for sensor in gs]
    avg_gs = sum(gs_vals) / 3

    # Only check ground sensors after 5 seconds have passed
    if current_time - start_time > 5.0:

        # RED TILE DETECTION
        if avg_gs > RED_THRESHOLD:
            if not red_tile_detected:
                red_tile_detected = True
                print("🔴 RED TILE DETECTED!")
                for led in leds:
                    led.set(1)
        else:
            if red_tile_detected:
                red_tile_detected = False
                for led in leds:
                    led.set(0)
                print("out of red zone!")

        # BLUE TILE DETECTION
        if avg_gs < BLUE_THRESHOLD:
            if not blue_tile_seen:
                blue_tile_seen = True
                blue_tile_found = False
                gx, gy = world_to_grid(gps.getValues()[0], gps.getValues()[1])
                blue_tile_border_y = gy
                print(f"🟦 BLUE TILE DETECTED at grid y={blue_tile_border_y}. Stopping robot.")
                blue_stop_start_time = current_time
                if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
                    log_odds_grid[gx, gy] += LO_OCCUPIED
                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            nx, ny = gx + dx, gy + dy
                            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                                log_odds_grid[nx, ny] += LO_OCCUPIED
                np.clip(log_odds_grid, LO_MIN, LO_MAX, out=log_odds_grid)
            elif blue_tile_seen and not blue_tile_found:
                blue_tile_found = True
                print("🟦 BLUE TILE DETECTED AGAIN. Switching to exploration.")
                blue_stop_start_time = None
                blue_rotation_start_time = None
                path_to_frontier = None
                waypoints = []
                selected_frontier = None

        if blue_tile_seen and not blue_tile_found and blue_stop_start_time is not None:
            stop_duration = 0.5
            if current_time - blue_stop_start_time < stop_duration:
                left_motor.setVelocity(0)
                right_motor.setVelocity(0)
                continue
            else:
                if blue_rotation_start_time is None:
                    blue_rotation_start_time = current_time
                    print("Stop complete. Performing 360-degree rotation.")
                rotation_duration = 1.5
                if current_time - blue_rotation_start_time < rotation_duration:
                    left_motor.setVelocity(-2.0)
                    right_motor.setVelocity(2.0)
                    continue
                else:
                    blue_rotation_start_time = None
                    blue_stop_start_time = None
                    print("Rotation complete. Switching to wall-following.")

    gps_values = gps.getValues()
    compass_values = compass.getValues()
    raw_heading = get_compass_heading(compass_values)

    if initial_gps is None:
        initial_gps = (gps_values[0], gps_values[1])

    relative_x = gps_values[0] - initial_gps[0]
    relative_y = gps_values[1] - initial_gps[1]
    heading = (raw_heading - 3.139309340651781 + 2 * math.pi) % (2 * math.pi)
    robot_pose = (relative_x, relative_y, heading)

    # Stuck detection
    current_position = (relative_x, relative_y)
    if blue_tile_found:
        if stuck_position is None:
            stuck_position = current_position
            stuck_start_time = current_time
        else:
            distance = math.sqrt((current_position[0] - stuck_position[0])**2 +
                                 (current_position[1] - stuck_position[1])**2)
            if distance < STUCK_THRESHOLD:
                if current_time - stuck_start_time >= STUCK_DURATION:
                    if not is_stuck:
                        print("Robot is stuck! Switching to wall-following mode.")
                        is_stuck = True
                        blue_tile_found = False
                        switch_position = current_position  # Store switch position
                        path_to_frontier = None
                        waypoints = []
                        selected_frontier = None
            else:
                stuck_position = current_position
                stuck_start_time = current_time
                is_stuck = False

    ranges = lidar.getRangeImage()
    fov = lidar.getFov()
    filtered_ranges = gaussian_filter(median_filter(ranges, size=5), sigma=0.5)
    lidar_points = transform_lidar_scan(filtered_ranges, fov, robot_pose)
    update_occupancy_grid((relative_x, relative_y), lidar_points)

    frame_counter += 1

    # ---------------- MODE SWITCH ---------------- #
    if not blue_tile_found:
        wall_following_control()

    # ---------------- A* EXPLORATION ---------------- #
    else:
        if frame_counter % 20 == 0 or path_to_frontier is None:
            frontiers = detect_frontiers(log_odds_grid)
            selected_frontier = find_nearest_frontier((relative_x, relative_y), frontiers)
            gx, gy = world_to_grid(relative_x, relative_y)

            if not frontiers:
                print("No frontiers found. Stopping robot.")
                left_motor.setVelocity(0)
                right_motor.setVelocity(0)
                waypoints = []
                path_to_frontier = None
            elif selected_frontier is not None:
                path_to_frontier = astar_path(log_odds_grid, (gx, gy), selected_frontier, 0.3)
                waypoints = path_to_waypoints(path_to_frontier)
            else:
                print("No valid frontier selected. Stopping robot.")
                left_motor.setVelocity(0)
                right_motor.setVelocity(0)
                waypoints = []
                path_to_frontier = None

        # ---------------- PURE PURSUIT ---------------- #
        if waypoints:
            lookahead_point = find_lookahead_point(robot_pose, waypoints)
            v_left, v_right = pure_pursuit_control(robot_pose, lookahead_point)
            left_motor.setVelocity(v_left)
            right_motor.setVelocity(v_right)

    # ---------------- Visualization ---------------- #
    if frame_counter % 20 == 0:
        frontiers = detect_frontiers(log_odds_grid) if blue_tile_found else None
        visualize_grid_with_robot(log_odds_grid, (relative_x, relative_y), frontiers, selected_frontier, path_to_frontier, explored=blue_tile_found)