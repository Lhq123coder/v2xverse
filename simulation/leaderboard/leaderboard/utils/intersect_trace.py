import math
import carla
from agents.navigation.local_planner import RoadOption
import numpy as np

def get_transform(position_info):
    x, y, z = position_info['coord']
    wp_position = opendrive_to_carla_transform(
        x, y, z + 1, position_info['heading']
    )
    return wp_position

def opendrive_to_carla_transform(x, y, z, h, p=0, r=0):
    """Convert object's pose from OpenDRIVE (right-hand) 
    into Transform in CARLA (left-hand).
    Paramters
    ---------
    x,y,z : float
        The global x coordinate in meters.
    h,p,r : float
        The global heading/pitch/roll angle in radians
    Returns
    -------
    transform : CARLA.Transform
    """
    h = np.rad2deg(h)
    p = np.rad2deg(p)
    r = np.rad2deg(r)
    transform = carla.Transform(
        carla.Location(x, -y, z),
        carla.Rotation(yaw=-h, pitch=p, roll=r)
    )
    return transform

def get_occludee_id(scenario_v2x_data):
    occludee_ids = [pair[1] for pair in scenario_v2x_data["occlusion_pairs"]]
    occludee = scenario_v2x_data['actor_list'][occludee_ids[0]]
    occludee_waypoint = occludee['waypoint']
    x, y, z = occludee_waypoint['coord']
    z += 0.2 if occludee_waypoint['lane_type'] == 'sidewalk' else 0.0
    
    # 将从场景文件读取的 OpenDRIVE 坐标和朝向(heading) 转换为 CARLA 使用的 Transform 对象（包含位置和旋转信息）
    occludee_transform = opendrive_to_carla_transform(
        x, y, z, occludee_waypoint['heading']
    )
    # 略微抬高 actor，以防止其初始位置与地面发生穿模。
    occludee_transform.location.z += 0.3
    return occludee_transform

def draw_path(world, path, color=carla.Color(r=0, g=255, b=0), life_time=50000.0):
    # for w in path:
    #     wp = w[0].location + carla.Location(z=0.5)
    #     size = 0.1
    #     world.debug.draw_point(wp, size=size, color=color, life_time=life_time)
    # for w, turn in path:
    #     wp = w.location + carla.Location(z=1)
    #     size = 0.1
    #     world.debug.draw_point(wp, size=size, color=color, life_time=life_time)
    for w in path:
        wp = w + carla.Location(z=1)
        size = 0.1
        world.debug.draw_point(wp, size=size, color=color, life_time=life_time)

# 生成行人轨迹，起点-终点插值法
def generate_pedestrian_trace(start_loc, end_loc, step=0.8):
    direction = end_loc - start_loc
    distance = math.sqrt(direction.x**2 + direction.y**2 + direction.z**2)
    if distance < 1e-3:
        return [start_loc]

    num_points = max(2, int(distance / step) + 1)
    trace = []
    for i in range(num_points + 1):
        t = i / num_points
        loc = carla.Location(
            x=start_loc.x + (end_loc.x - start_loc.x) * t,
            y=start_loc.y + (end_loc.y - start_loc.y) * t,
            z=start_loc.z + (end_loc.z - start_loc.z) * t,
        )
        trace.append(loc)
    return trace

# 车辆行驶路径
def get_route(grp, start, end):
    # route = []
    # interpolated_trace = grp.trace_route(start, end)
    # # 将计算出的路径段添加到最终的路线列表中。
    # for wp_tuple in interpolated_trace:
    #     route.append((wp_tuple[0].transform, wp_tuple[1]))
    # return route

    route = []
    interpolated_trace = grp.trace_route(start, end)
    # 将计算出的路径段添加到最终的路线列表中。
    for wp_tuple in interpolated_trace:
        route.append(wp_tuple[0].transform.location)
        # route.append((wp_tuple[0].transform, wp_tuple[1])) # 改
    return route

def looking_path(world, grp, occ_transform, ego_path, distance_between_points = 1):
    current_waypoint = world.get_map().get_waypoint(occ_transform.location)
    occ_path = []
    min_dist = float('inf')
    min_point_end = None
    conflict_point = None

    while True:
        next_waypoints = current_waypoint.next(distance_between_points) # 获取下一个点
        # current_waypoint.previous(distance) # 获取前一个点
        # current_waypoint.get_left_lane(): 获取当前路径点左侧相邻车道上的一个等效路径点。
        # current_waypoint.get_right_lane(): 获取当前路径点右侧相邻车道上的一个等效路径点。
        
        if len(next_waypoints) > 1:
            for next_waypoint in next_waypoints:
                waypoint_end = next_waypoint.next(30)
                # print(f"waypoint_end:{waypoint_end[0].transform}")
                
                interpolated_trace = grp.trace_route(next_waypoint.transform.location, waypoint_end[0].transform.location)
                # print(len(interpolated_trace))
                # te = []
                # for wp_tuple in interpolated_trace:
                #     te.append((wp_tuple[0].transform, wp_tuple[1]))
                # draw_path(world, te, carla.Color(r=255, g=255, b=0))
                # dist = float('inf')

                for wp_tuple in interpolated_trace:
                    # world.debug.draw_point(wp_tuple[0].transform.location, size=0.2, color=carla.Color(r=255, g=0, b=0), life_time=5000.0)
                    conflict_point = None
                    for ego_w in ego_path:
                        dist = ego_w[0].location.distance(wp_tuple[0].transform.location)
                        # print(f"dist: {dist}")
                        if abs(dist) <= 0.5:
                            print(f"冲突点: {wp_tuple[0]}")
                            conflict_point = wp_tuple[0]
                            world.debug.draw_point(conflict_point.transform.location + carla.Location(z=1), size=0.1, color=carla.Color(r=255, g=0, b=0), life_time=5000.0)
                            e_c_dis = ego_w[0].location.distance(ego_path[0][0].location)
                            
                            if e_c_dis < min_dist:
                                min_dist = e_c_dis
                                # min_point_end = waypoint_end[0]
                                min_point_end = conflict_point.next(20)[0]

                            break
                    # route.append((wp_tuple[0].transform, wp_tuple[1]))
                    if conflict_point:
                        break

            occ_path = get_route(grp, occ_transform.location, min_point_end.transform.location)
            world.debug.draw_point(min_point_end.transform.location, size=0.2, color=carla.Color(r=0, g=0, b=255), life_time=5000.0)
            break
            
        else:
            current_waypoint = next_waypoints[0]
            for ego_w in ego_path:
                dist = ego_w[0].location.distance(current_waypoint.transform.location)
                if abs(dist) <= 0.5:
                    print(f"冲突点: {current_waypoint}")
                    conflict_point = current_waypoint
                    world.debug.draw_point(current_waypoint.transform.location + carla.Location(z=1), size=0.1, color=carla.Color(r=255, g=0, b=0), life_time=5000.0)
                    min_point_end = current_waypoint.next(20)[0]
                    break
            if min_point_end:
                occ_path = get_route(grp, occ_transform.location, min_point_end.transform.location)
                world.debug.draw_point(min_point_end.transform.location, size=0.2, color=carla.Color(r=0, g=0, b=255), life_time=5000.0)
                break
    
    print(f"conflict_point: {conflict_point}")
    draw_path(world, occ_path, carla.Color(r=255, g=255, b=0))
    return conflict_point, occ_path, min_point_end

# 适用于人行道、非机动车道或任何不遵循车道拓扑的位置。
def get_location_before_distance_geom(transform, distance=30):
    """
    通过几何向量计算，获取给定 Transform 后方（即“前一段距离”）的坐标点。
    适用于人行道、非机动车道或任何不遵循车道拓扑的位置。
    
    参数:
        world (carla.World): CARLA 世界对象
        transform (carla.Transform): 当前的 Transform (包含位置和朝向)
        distance (float): 查找的距离（单位: 米）

    返回:
        carla.Location: 后退 distance 米的坐标点
    """
    location = transform.location
    # 获取偏航角（CARLA中的 yaw 是度数，需要转为弧度）
    yaw_rad = math.radians(transform.rotation.yaw)

    # 计算反向向量（因为是求前一段距离，所以是当前位置往后退）
    dx = -math.cos(yaw_rad) * distance
    dy = -math.sin(yaw_rad) * distance

    # 计算新的位置
    previous_location = carla.Location(
        x=location.x + dx,
        y=location.y + dy,
        z=location.z  # 保持原有的高度
    )

    # 组合新的 Location 和 原有的 Rotation，生成全新的 Transform
    previous_transform = carla.Transform(previous_location, transform.rotation)
    
    return previous_transform

# 车道前方指定距离
def get_waypoint_before_distance(waypoint, distance = 30):
    """
    获取给定 waypoint 前方指定距离的 waypoint
    参数:
        waypoint (carla.Waypoint): 当前的道路点
        distance (float): 查找的距离（单位: 米）

    返回:
        carla.Waypoint: 前 distance 米的 waypoint
    """
    # CARLA 中 previous() 返回沿车道反方向的 waypoint 列表（通常长度为 1）
    previous_waypoints = waypoint.previous(distance)
    if len(previous_waypoints) == 0:
        print(f"[Warning] No previous waypoint found {distance}m before this point.")
        return None
    return previous_waypoints[0]

def get_waypoint_next_distance(waypoint, distance = 30):
    """
    获取给定 waypoint 后方指定距离的 waypoint
    参数:
        waypoint (carla.Waypoint): 当前的道路点
        distance (float): 查找的距离（单位: 米）

    返回:
        carla.Waypoint: 后 distance 米的 waypoint
    """
    # CARLA 中 previous() 返回沿车道反方向的 waypoint 列表（通常长度为 1）
    next_waypoints = waypoint.next(distance)
    if len(next_waypoints) == 0:
        print(f"[Warning] No next waypoint found {distance}m before this point.")
        return None
    return next_waypoints[0]


def calculate_point_curvature(p1, p2, p3):
    """
    使用三点法 (Menger Curvature) 计算 p2 点的曲率。
    p1, p2, p3 是 (x, y) 坐标元组。
    """
    x1 = p1.x
    y1 = p1.y
    x2 = p2.x
    y2 = p2.y
    x3 = p3.x
    y3 = p3.y

    # 计算三边长
    a = np.linalg.norm(np.array([x2, y2]) - np.array([x3, y3]))
    b = np.linalg.norm(np.array([x1, y1]) - np.array([x3, y3]))
    c = np.linalg.norm(np.array([x1, y1]) - np.array([x2, y2]))

    # 计算三角形面积 (Shoelace formula)
    area = 0.5 * abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))

    # 避免除零错误（三点共线时）
    denominator = a * b * c
    if denominator < 1e-10:
        return 0.0

    # 计算曲率
    kappa = (4 * area) / denominator
    return kappa

def calculate_route_curvature(route):
    curvatures = []
    # 注意：第一个点和最后一个点无法计算曲率
    curvatures.append(0.0)  # 第一个点曲率为0
    for i in range(1, len(route) - 1):
        p1 = route[i-1][0].location
        p2 = route[i][0].location
        p3 = route[i+1][0].location
        
        # 为了防止点靠得太近导致数值不稳定，可以适当跳过一些点
        # 简单的实现：
        kappa = calculate_point_curvature(p1, p2, p3)
        curvatures.append(kappa)
    curvatures.append(0.0)  # 最后一个点曲率为0
    # print(f"ego路线的曲率{curvatures}")
    return curvatures

def predict_time_with_kinematics(global_path, max_speed, min_speed=0.5):
    """
    使用 v2x_controller.py 中的运动学模型（弯道限速逻辑）来预测行驶时间。

    参数:
    global_path (list or np.array): 
        一个包含 [x, y] 坐标的列表或Numpy数组，代表从当前位置到目标点的完整路径。
    config (dict): 
        包含配置参数的字典，必须包含 'max_speed'。
    min_speed (float): 
        一个假设的最低速度 (m/s)，用于防止除以零，
        以防模型因路径点重叠而计算出0。

    返回:
    float: 预测的总行驶时间（秒）。
    """
    
    # 确保路径是 numpy 数组
    path_points = np.array(global_path)
    if len(path_points) < 2:
        return 0.0  # 路径太短，无需时间

    total_time = 0.0
    max_speed = max_speed # 从配置中获取最大速度
    total_length = 0

    # 遍历路径上的每一个“路段”（从点 i 到点 i+1）
    for i in range(len(path_points) - 1):
        
        segment_start_point = path_points[i]
        segment_end_point = path_points[i+1]
        
        # 1. 计算当前小路段的长度
        segment_length = np.linalg.norm(segment_end_point - segment_start_point)
        # print(f"小段距离：{segment_length}")
        total_length = total_length + segment_length
        if segment_length < 1e-5:
            continue # 路径点重合，跳过

        # 2. 模拟规划器：获取接下来的10个“局部路径点”
        # 提到 waypoints 是 10 * 2
        lookahead_path = path_points[i : i + 10] 

        # 3. 应用 v2x_controller.py 中的核心运动学模型
        
        # 如果剩余路径点少于3个，无法计算 np.diff(displacement)[:3]，
        # 我们假设此时已接近终点或在直线上，可以全速行驶。
        if len(lookahead_path) < 3:
            segment_target_speed = max_speed
        else:
            # a. 将局部路径点转换为相对于当前位置(segment_start_point)的坐标
            relative_waypoints = lookahead_path - segment_start_point
            
            # b. 计算到每个局部路径点的直线距离
            # displacement = np.linalg.norm(waypoints, ord=2, axis=1)
            displacement = np.linalg.norm(relative_waypoints, ord=2, axis=1)
            
            # c. 计算相邻路径点间的距离（即稀疏度）
            # desired_speed = np.mean(np.diff(displacement)[:3]) * 5 * self.config['max_speed'] / 5
            mean_diff = np.mean(np.diff(displacement)[:3])

            # d. 计算基于弯道（路径稀疏度）的期望速度
            desired_speed_from_curve = mean_diff * 5 * max_speed / 5
            
            # e. 目标速度是“弯道限速”和“最大速度”中的较小者
            segment_target_speed = min(desired_speed_from_curve, max_speed)

        # 4. 计算本路段的实际行驶速度（简化模型）
        # 我们假设车辆立即调整到该路段的限制速度
        # 并设置一个最低速度保护
        segment_speed = max(segment_target_speed, min_speed)
        # print(f"每段速度: {segment_speed}")
        # 5. 计算行驶本路段所需的时间 (t = d / v)
        segment_time = segment_length / segment_speed
        
        # 6. 累加总时间
        total_time += segment_time

    print(f"总长度: {total_length}")
    return total_time

    