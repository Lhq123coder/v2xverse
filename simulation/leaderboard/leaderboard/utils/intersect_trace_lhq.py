import carla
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

def occlusion_pairs(scenario_v2x_data):
    return scenario_v2x_data["occlusion_pairs"]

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

def draw_path(world, path, color=carla.Color(r=255, g=255, b=0), life_time=50.0):
    """
    在CARLA世界中可视化一条路径。

    :param world: carla.World 对象
    :param path: 要绘制的路径，格式为 [(carla.Waypoint, carla.RoadOption), ...]
    :param color: 路径的颜色，默认为绿色
    :param life_time: 绘制的箭头在世界中持续的时间（秒）
    """
    # 遍历路径中的每一个航点
    for waypoint_tuple in path:
        # 路径元组的第一个元素是 carla.Waypoint 对象
        waypoint = waypoint_tuple[0]
        transform = waypoint.transform
        
        # 定义箭头的起点（航点位置）和终点（航点前方1米的位置）
        begin = transform.location + carla.Location(z=0.5) # 稍微抬高一点，避免穿到地下去
        end = begin + transform.get_forward_vector()
        
        # 绘制箭头
        world.debug.draw_arrow(begin, end, 
                               arrow_size=0.2, # 箭头大小
                               thickness=0.1,  # 箭头线宽
                               color=color, 
                               life_time=life_time)

def calculate_path_distance(path):
    """计算由 trace_route 返回的路径的总长度"""
    distance = 0.0
    if len(path) < 2:
        return 0.0
    for i in range(len(path) - 1):
        loc1 = path[i][0].transform.location
        loc2 = path[i+1][0].transform.location
        distance += loc1.distance(loc2)
    return distance

def find_intersecting_path(world, grp, occludee_waypoint, route_ego, num_candidates=15):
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
    # 1.筛选候选相交点
    # 忽略主路径的前20%，以避免在起点附近立即相交
    search_start_index = int(len(route_ego) * 0.2)
    if len(route_ego) <= search_start_index:
        print("ego路径太短")
        return None

    # 在主路径的剩余部分均匀采样
    candidate_indices = np.linspace(search_start_index, len(route_ego) - 1, num_candidates, dtype=int)
    candidate_tuples = [route_ego[i] for i in candidate_indices]

    min_cost = float('inf')
    best_intersection_point_transform = None
    best_path_to_intersection = None

    print(f"正在为 Actor 从 {start_location} 开始搜索路径...")
    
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

def occludee_trajectory(scenario_v2x_data):
    part = scenario_v2x_data['id'].split('_')
    scenario_v2x_type = part[0]

def getwayPointById(scenario_v2x_data, id):
    list=scenario_v2x_data["actor_list"]
    for actor in list:
        if actor["id"]==id:
            print(actor["waypoint"])
            return actor["waypoint"]
        
        