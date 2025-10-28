
import operator
import datetime
import math
import py_trees
import numpy as np

from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import InTriggerDistanceToLocation
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import calculate_distance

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



class InTriggerToMoveOccPos(InTriggerDistanceToLocation):
    """
    This class contains the trigger (condition) for a distance to a fixed
    location of a scenario, and move the starting position of occludee

    Important parameters:
    - actor: CARLA actor to execute the behavior
    - target_location: Reference location (carla.location)
    - name: Name of the condition
    - distance: Trigger distance between the actor and the target location in meters

    The condition terminates with SUCCESS, when the actor reached the target distance to the given location
    """
    def __init__(self,
                 actor,
                 occludee,
                 occludee_speed,
                 ego_trace,
                 target_location,
                 distance,
                 comparison_operator=operator.lt,
                 name="InTriggerDistanceToLocation"):
        """
        Setup trigger distance
        """
        super(InTriggerDistanceToLocation, self).__init__(name)
        self.logger.debug("%s.__init__()" % (self.__class__.__name__))
        self._target_location = target_location
        self._actor = actor
        self._occludee = occludee
        self._occludee_speed = occludee_speed
        self._ego_trace = ego_trace
        self._distance = distance
        self._comparison_operator = comparison_operator

    def update(self):
        """
        Check if the actor is within trigger distance to the target location
        """

        new_status = py_trees.common.Status.RUNNING

        location = CarlaDataProvider.get_location(self._actor)

        if location is None:
            return new_status

        if self._comparison_operator(calculate_distance(
                location, self._target_location), self._distance):
            new_status = py_trees.common.Status.SUCCESS
            # 
            ego_velocity = self._actor.get_velocity()
            ego_speed = (ego_velocity.x**2 + ego_velocity.y**2 + ego_velocity.z**2) ** 0.5
            print(f"################ego当前速度: {ego_speed:.2f} m/s")
            ego_time = predict_time_with_kinematics(self._ego_trace, ego_speed)
            print(f"冲突起点: {self._ego_trace[0]}")
            print(f"冲突末点: {self._ego_trace[-1]}")
            print(f"还有多久到: {ego_time}")
            occludee_to_conflict = self._occludee_speed * ego_time
            print(f"需要放多远: {occludee_to_conflict}")

        self.logger.debug("%s.update()[%s->%s]" % (self.__class__.__name__, self.status, new_status))

        return new_status