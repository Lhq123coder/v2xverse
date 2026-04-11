#!/usr/bin/env python
# Copyright (c) 2018-2019 Intel Labs.
# authors: German Ros (german.ros@intel.com), Felipe Codevilla (felipe.alcm@gmail.com)
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
用于操纵路线的模块，通过使其更密集或更稀疏（在一定参数范围内）。
它还包含将CARLA世界位置转换为GPS坐标的函数。
Module to manipulate the routes, by making then more or less dense (Up to a certain parameter).
It also contains functions to convert the CARLA world location do GPS coordinates.
"""

import math
import xml.etree.ElementTree as ET
import carla

# # 全局路径规划器，用于在路网中寻找路径
from agents.navigation.global_route_planner import GlobalRoutePlanner
# from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO
# 定义了道路选项，如左转、直行等
from agents.navigation.local_planner import RoadOption


# 将世界坐标转换为GPS坐标。
def _location_to_gps(lat_ref, lon_ref, location):
    """
    Convert from world coordinates to GPS coordinates
    :param lat_ref: latitude reference for the current map
    :param lon_ref: longitude reference for the current map
    :param location: location to translate
    :return: dictionary with lat, lon and height
    """

    EARTH_RADIUS_EQUA = 6378137.0   # pylint: disable=invalid-name
    scale = math.cos(lat_ref * math.pi / 180.0)
    mx = scale * lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
    my = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + lat_ref) * math.pi / 360.0))
    mx += location.x
    my -= location.y

    lon = mx * 180.0 / (math.pi * EARTH_RADIUS_EQUA * scale)
    lat = 360.0 * math.atan(math.exp(my / (EARTH_RADIUS_EQUA * scale))) / math.pi - 90.0
    z = location.z

    return {'lat': lat, 'lon': lon, 'z': z}


# 将整条路线的所有航点都转换为GPS坐标。
def location_route_to_gps(route, lat_ref, lon_ref):
    """
        Locate each waypoint of the route into gps, (lat long ) representations.
    :param route:
    :param lat_ref:
    :param lon_ref:
    :return:
    """
    gps_route = []

    for transform, connection in route:
        gps_point = _location_to_gps(lat_ref, lon_ref, transform.location)
        gps_route.append((gps_point, connection))

    return gps_route


# 用于从地图的OpenDRIVE文件中获取GPS参考基准。
def _get_latlon_ref(world):
    """
    Convert from waypoints world coordinates to CARLA GPS coordinates
    :return: tuple with lat and lon coordinates
    """
    xodr = world.get_map().to_opendrive()
    tree = ET.ElementTree(ET.fromstring(xodr))

    # default reference
    lat_ref = 42.0
    lon_ref = 2.0

    for opendrive in tree.iter("OpenDRIVE"):
        for header in opendrive.iter("header"):
            for georef in header.iter("geoReference"):
                if georef.text:
                    str_list = georef.text.split(' ')
                    for item in str_list:
                        if '+lat_0' in item:
                            lat_ref = float(item.split('=')[1])
                        if '+lon_0' in item:
                            lon_ref = float(item.split('=')[1])
    return lat_ref, lon_ref


# 用于对一个密集的路线进行降采样（使其变得稀疏）。
def downsample_route(route, sample_factor):
    """
    Downsample the route by some factor.
    :param route: the trajectory , has to contain the waypoints and the road options
                轨迹，包含航点和道路选项。
    :param sample_factor: Maximum distance between samples
                采样点之间的最大距离。
    :return: returns the ids of the final route that can
                返回最终路线点的索引列表。
    """

    ids_to_sample = []
    prev_option = None  # 记录上一个点的道路选项。
    dist = 0    # # 用于累积距离。

    for i, point in enumerate(route):
        curr_option = point[1]  # 获取当前点的道路选项（如左转，直行等）。

        # Lane changing
        # 如果是变道操作，保留这个点。
        if curr_option in (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT):
            ids_to_sample.append(i)
            dist = 0

        # When road option changes
        # 如果道路选项发生了变化（且不是从变道操作变过来的），保留这个点
        elif prev_option != curr_option and prev_option not in (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT):
            ids_to_sample.append(i)
            dist = 0

        # After a certain max distance
        # 如果自上一个采样点以来行驶的距离超过了sample_factor，保留这个点。
        elif dist > sample_factor:
            ids_to_sample.append(i)
            dist = 0

        # At the end
        # 如果这是路线的最后一个点，无条件保留。
        elif i == len(route) - 1:
            ids_to_sample.append(i)
            dist = 0

        # Compute the distance traveled
        # 累加与上一个点之间的距离。
        else:
            curr_location = point[0].location
            prev_location = route[i-1][0].location
            dist += curr_location.distance(prev_location)

        # 更新上一个点的道路选项。
        prev_option = curr_option

    return ids_to_sample

def _fix_grp_graph_weights(grp):
    """
    修正 GlobalRoutePlanner 内部图的边权重：
    原始实现使用 len(path)+1（waypoint数量）作为权重，而非实际几何距离。
    这会导致在分叉路口处 A* 无法选择最短路径，因为短路段（尤其路口内部连接段）
    的 waypoint 数量不能准确反映实际距离。
    此函数将所有边权重替换为沿 path 的真实几何距离（米）。
    """
    for u, v, data in grp._graph.edges(data=True):
        entry_wp = data.get('entry_waypoint')
        exit_wp = data.get('exit_waypoint')
        if entry_wp is None or exit_wp is None:
            continue
        path = data.get('path', [])
        waypoints = [entry_wp] + path + [exit_wp]
        total_distance = 0.0
        for i in range(1, len(waypoints)):
            total_distance += waypoints[i].transform.location.distance(
                waypoints[i - 1].transform.location)
        data['length'] = max(total_distance, 1e-6)


# 对稀疏的航点轨迹进行插值，生成一个密集的轨迹。
# 其实就是根据xml的waypoints生成遵守交通规则的全局路径, ego会根据这些密集的点位进行导航任务
def interpolate_trajectory(world, waypoints_trajectory, hop_resolution=1.0):
    """
    Given some raw keypoints interpolate a full dense trajectory to be used by the user.
    returns the full interpolated route both in GPS coordinates and also in its original form.
    
    Args:
        - world: an reference to the CARLA world so we can use the planner
        - waypoints_trajectory: the current coarse trajectory
                稀疏的关键航点列表(xml的waypoint).
        - hop_resolution: is the resolution, how dense is the provided trajectory going to be made
    """

    '''
    # carla 0.9.10.1
    dao = GlobalRoutePlannerDAO(world.get_map(), hop_resolution)
    grp = GlobalRoutePlanner(dao)
    grp.setup()
    '''
    # carla 0.9.12
    grp = GlobalRoutePlanner(world.get_map(), hop_resolution)
    # 修正图边权重为实际几何距离，解决分叉路口不选最短路径的问题
    _fix_grp_graph_weights(grp)
    # Obtain route plan
    route = []
    # 遍历稀疏航点列表，每次处理相邻的两个点。
    for i in range(len(waypoints_trajectory) - 1):   # Goes until the one before the last.

        waypoint = waypoints_trajectory[i]
        waypoint_next = waypoints_trajectory[i + 1]
        print(f"waypoints_trajectory_start: {waypoint}")
        print(f"waypoints_trajectory_end: {waypoint_next}")
        # 使用全局规划器的 trace_route 方法来计算这两个点之间的密集路径。
        interpolated_trace = grp.trace_route(waypoint, waypoint_next)
        # 将计算出的路径段添加到最终的路线列表中。
        for wp_tuple in interpolated_trace:
            route.append((wp_tuple[0].transform, wp_tuple[1]))

    print(f"route_start: :{ route[0][0]}")
    print(f"route_end: :{ route[-1][0]}")
    lat_ref, lon_ref = _get_latlon_ref(world)

    return location_route_to_gps(route, lat_ref, lon_ref), route, grp
