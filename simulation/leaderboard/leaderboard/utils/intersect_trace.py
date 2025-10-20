import math
import carla
from agents.navigation.local_planner import RoadOption
import numpy as np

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
    for w in path:
        wp = w.location + carla.Location(z=0.5)
        size = 0.1
        world.debug.draw_point(wp, size=size, color=color, life_time=life_time)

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
        route.append(wp_tuple[0].transform)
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
            # draw_path(world, occ_path, carla.Color(r=255, g=255, b=0))
            break
            
        else:
            current_waypoint = next_waypoints[0]
            for ego_w in ego_path:
                dist = ego_w[0].location.distance(current_waypoint.transform.location)
                if abs(dist) <= 0.5:
                    print(f"冲突点~: {current_waypoint}")
                    conflict_point = current_waypoint
                    world.debug.draw_point(current_waypoint.transform.location + carla.Location(z=1), size=0.1, color=carla.Color(r=255, g=0, b=0), life_time=5000.0)
                    min_point_end = current_waypoint.next(10)[0]
                    break
            if min_point_end:
                occ_path = get_route(grp, occ_transform.location, min_point_end.transform.location)
                world.debug.draw_point(min_point_end.transform.location, size=0.2, color=carla.Color(r=0, g=0, b=255), life_time=5000.0)
                # draw_path(world, occ_path, carla.Color(r=255, g=255, b=0))
                break
    
    print(f"conflict_point: {conflict_point}")
    draw_path(world, occ_path, carla.Color(r=255, g=255, b=0))
    return conflict_point, occ_path, min_point_end.transform.location



# def calculate_path_distance(path):
#     """计算由 trace_route 返回的路径的总长度"""
#     distance = 0.0
#     if len(path) < 2:
#         return 0.0
#     for i in range(len(path) - 1):
#         loc1 = path[i][0].transform.location
#         loc2 = path[i+1][0].transform.location
#         distance += loc1.distance(loc2)
#     return distance


# def project_straight_path(world, grp, start_transform, path_length=20.0):
#     """
#     从给定的起点开始，投影出一条遵循“直行”规则的路径。
    
#     :param world: carla.World 对象
#     :param start_transform: 遮挡物的起始 carla.Transform
#     :param path_length: 投影路径的长度（米）
#     :return: carla.Waypoint 列表，代表投影出的路径
#     """
    
#     # 1. 计算一个遥远的虚拟终点
#     start_location = start_transform.location
#     forward_vector = start_transform.get_forward_vector()
#     end_location = start_location + forward_vector * path_length
    
#     # 2. 使用 GRP 规划路径
#     # GRP 会自动处理十字路口，并选择最接近直行的路线
#     path_waypoints = grp.trace_route(start_location, end_location)
    
#     # 只返回 waypoints 部分
#     return [wp for wp, _ in path_waypoints]

# def find_intersecting_path_point(path_occludee, route_ego):
#     """
#     在两条路径之间找到最近接近点，并返回 ego 路径上的那个点作为冲突点。

#     :param path_occludee: 遮挡物的投影路径 (carla.Waypoint 列表)
#     :param route_ego: 主车的规划路径 (carla.Transform 列表)
#     :return: route_ego 上的 carla.Transform 作为冲突点, 以及最小距离
#     """
#     if not path_occludee or not route_ego:
#         return None, float('inf')

#     min_dist = float('inf')
#     best_conflict_point = None

#     # 遍历主车路径上的每一个点
#     for ego_transform in route_ego:
#         ego_loc = ego_transform.location
#         # 在遮挡物投影路径上寻找离当前ego点最近的点
#         for occ_waypoint in path_occludee:
#             occ_loc = occ_waypoint.transform.location
#             dist = ego_loc.distance(occ_loc)
            
#             if dist < min_dist:
#                 min_dist = dist
#                 # 我们要找的是 ego 路径上的点
#                 best_conflict_point = ego_transform
                
#     return best_conflict_point, min_dist

# def find_intersecting_path(world, grp, occludee_waypoint, route_ego):
#     path_occludee = project_straight_path(world, grp, occludee_waypoint, path_length=50.0)
    
#     if not path_occludee:
#         print("无法为遮挡物投影路径！")
#         return
#     candidate_transform = [i for i, _ in route_ego]
#     # 2. 寻找最优冲突点
#     conflict_point, min_distance = find_intersecting_path_point(path_occludee, candidate_transform)
#     if conflict_point:
#         print(f"找到最优冲突点: {conflict_point.location}")
#         print(f"两条路径的最小接近距离: {min_distance:.2f} 米")
#         world.debug.draw_point(conflict_point.location + carla.Location(z=0.5), size=0.5, color=carla.Color(255, 0, 0), life_time=50000.0)
#         world.debug.draw_string(conflict_point.location, 'CONFLICT', color=carla.Color(255,0,0), life_time=50000)

#         # 可视化遮挡物投影路径
#         for occ_waypoint in path_occludee:
#             world.debug.draw_point(occ_waypoint.transform.location, size=0.1, color=carla.Color(0, 0, 0), life_time=50000)

#     return None



'''
def find_intersecting_path_v2(world, grp, occludee_waypoint, route_ego):
    min_dist = float('inf')
    candidate_transform = [i for i, _ in route_ego[1:]]
    best_conflict_point = None
    best_conflict_path = None
    for ego_candi_point in candidate_transform:
        # print(f"occludee_waypoint.location: {occludee_waypoint.location}")
        # print(f"egp_candi_point: {egp_candi_point}")
        path_waypoints = grp.trace_route(occludee_waypoint.location, ego_candi_point.location)
        if path_waypoints[0][0].transform.location.distance(path_waypoints[-1][0].transform.location) > 150:
            continue
        ego_loc = ego_candi_point.location
        for w1, w2 in path_waypoints:
            if w2 == RoadOption.CHANGELANERIGHT or w2 == RoadOption.CHANGELANELEFT:
                break
            
            occ_loc = w1.transform.location
            dist = ego_loc.distance(occ_loc)
            if dist < min_dist:
                min_dist = dist
                # 我们要找的是 ego 路径上的点
                best_conflict_point = ego_candi_point
                best_conflict_path = path_waypoints

    world.debug.draw_point(best_conflict_point.location + carla.Location(z=0.5), size=0.5, color=carla.Color(255, 0, 0), life_time=50000.0)
    world.debug.draw_string(best_conflict_point.location, 'CONFLICT', color=carla.Color(255,0,0), life_time=50000)
    # draw_path(world, best_conflict_path)

    return None
'''
'''
def find_intersecting_path_v2(world, grp, occludee_waypoint, route_ego, num_candidates=15):
    """
    根据给定的起点，为actor计算一条和 interpolated_trace_ego 相交的最优路径。

    carla.GlobalRoutePlanner 实例
    occludee_waypoint: 第二个actor的 carla.Transform
    interpolated_trace_ego: ego路径
    num_candidates: 在主路径上采样的候选交叉点数量
    """
    if isinstance(occludee_waypoint, carla.Waypoint):
        start_location = occludee_waypoint.transform.location
    elif isinstance(occludee_waypoint, carla.Transform):
        start_location = occludee_waypoint.location
    else:
        print("错误: occludee_start_pose 类型不支持, 需要 carla.Transform 或 carla.Waypoint。")
        return None

    print(f"occludee_waypoint: {occludee_waypoint}")
    # 在主路径均匀采样
    candidate_indices = np.linspace(0, len(route_ego) - 1, num_candidates, dtype=int)
    candidate_tuples = [route_ego[i] for i in candidate_indices]

    min_cost = float('inf')
    best_intersection_point_transform = None
    best_path_to_intersection = None
    
    # 2 & 3. 遍历候选点，计算并评估路径成本
    for candidate_transform, _ in candidate_tuples:
        # 尝试规划从 actor 起点到候选交叉点的路径
        path_to_candidate = grp.trace_route(start_location, candidate_transform.location)
        
        # 如果路径存在
        if path_to_candidate:
            cost = calculate_path_distance(path_to_candidate)
            
            # 4. 选择最优交叉点
            if cost < min_cost:
                min_cost = cost
                best_intersection_point_transform = candidate_transform
                best_path_to_intersection = path_to_candidate

    # 如果没有找到任何可行的路径
    if not best_path_to_intersection:
        print("未能找到任何与主路径相交的可行路径。")
        return None

    print(f"找到最优交叉点，路径成本: {min_cost:.2f} 米")

    # 5. 生成完整路径
    if best_intersection_point_transform is None:
        print("错误: 未能确定最佳交叉点。")
        return None
    best_intersection_waypoint = world.get_map().get_waypoint(best_intersection_point_transform.location)
    
    if best_intersection_waypoint is None:
        print("错误: 无法将最佳交叉点位置匹配到地图上的航点。")
        return best_path_to_intersection # 至少返回第一段路

    # ---- 修改点 4: 现在可以安全地在Waypoint上调用 .next() ----
    try:
        # return best_path_to_intersection
        end_waypoint_tuple = best_intersection_waypoint.next(2)
        if not end_waypoint_tuple:
            print("警告：最优交叉点已是路段尽头，无法继续向前规划。")
            return best_path_to_intersection
            
        end_waypoint_actor2 = end_waypoint_tuple[0]
        path_after_intersection = grp.trace_route(best_intersection_waypoint.transform.location, end_waypoint_actor2.transform.location)
        
        final_path = best_path_to_intersection + path_after_intersection
        return final_path
    except IndexError:
        print("警告：最优交叉点已是路段尽头，无法继续向前规划。")
        return best_path_to_intersection
'''

'''
def looking_waypoints(world, occ_transform, distance_between_points = 1.0, num_points_to_generate = 50):
    current_waypoint = world.get_map().get_waypoint(occ_transform.location)
    waypoints_ahead = []
    queue = [(current_waypoint, 0)]
    num = 0
    i = 0
    while i < num_points_to_generate - 1:
        current_waypoint, i = queue[num]
        waypoints_ahead.append(current_waypoint)
        num += 1
        # .next(distance) 返回的是一个列表，因为车道可能会分叉
        # 在简单的直路上，我们通常取第一个元素 [0]
        next_waypoints = current_waypoint.next(distance_between_points)
        
        for next_waypoint in next_waypoints:
            queue.append((next_waypoint, i+1))

    for i, wp in enumerate(waypoints_ahead):
        world.debug.draw_string(wp.transform.location, str(i), draw_shadow=False,
                                color=carla.Color(r=255, g=0, b=0), life_time=10000.0,
                                persistent_lines=True)
        world.debug.draw_arrow(wp.transform.location, wp.transform.location + wp.transform.get_forward_vector(), life_time=10000)
    return waypoints_ahead
'''
    