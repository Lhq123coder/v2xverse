#!/usr/bin/env python

# Copyright (c) 2019 Intel Corporation
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
This module provides Challenge routes as standalone scenarios
"""

from __future__ import print_function

import math
import os
import sys
import xml.etree.ElementTree as ET
import numpy.random as random
import torch
import py_trees
import matplotlib.pyplot as plt
import numpy as np
from typing import List
import carla

from agents.navigation.local_planner import RoadOption

# pylint: disable=line-too-long
from srunner.scenarioconfigs.scenario_configuration import ScenarioConfiguration, ActorConfigurationData
# pylint: enable=line-too-long
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import Idle, ScenarioTriggerer
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenarios.basic_scenario import BasicScenario

from srunner.scenarios.jun_left_straight import JunLeftStraight
from srunner.scenarios.jun_straight_straight import JunStraight
from srunner.scenarios.jun_ramp import JunRamp
from srunner.scenarios.jun_ped_crosswalk import JunPedCrossWalk
from srunner.scenarios.straight_ped_crosslane import StraightPedCrossLane

from srunner.scenariomanager.scenarioatomics.atomic_criteria import (CollisionTest,
                                                                     InRouteTest,
                                                                     RouteCompletionTest,
                                                                     OutsideRouteLanesTest,
                                                                    #  RunningRedLightTest,
                                                                    #  RunningStopTest,
                                                                     ActorSpeedAboveThresholdTest)
from srunner.tools.scenario_helper import get_location_in_distance_from_wp

from leaderboard.utils.intersect_trace import (get_route,  # veh
                                               generate_pedestrian_trace, # ped
                                               get_waypoint_before_distance,  # veh
                                               get_location_before_distance_geom, # ped
                                               draw_path,
                                               predict_time_with_kinematics)

from leaderboard.utils.route_parser import RouteParser, TRIGGER_THRESHOLD, TRIGGER_ANGLE_THRESHOLD
from leaderboard.utils.route_manipulation import interpolate_trajectory
from leaderboard.sensors.fixed_sensors import TrafficLightSensor
from simulation.scenario_runner.srunner.scenarios import ScenarioClassRegistry


ROUTESCENARIO = ["RouteScenario"]

SECONDS_GIVEN_PER_METERS = 0.8 # for timeout
INITIAL_SECONDS_DELAY = 8.0

NUMBER_CLASS_TRANSLATION = {
    "Scenario1": JunStraight,
    "Scenario2": JunLeftStraight,
    "Scenario3": JunPedCrossWalk,
    "Scenario4": StraightPedCrossLane,
    "Scenario5": JunRamp
}


def oneshot_behavior(name, variable_name, behaviour):
    """
    This is taken from py_trees.idiom.oneshot.
    """
    # Initialize the variables
    blackboard = py_trees.blackboard.Blackboard()
    _ = blackboard.set(variable_name, False)

    # Wait until the scenario has ended
    subtree_root = py_trees.composites.Selector(name=name)
    check_flag = py_trees.blackboard.CheckBlackboardVariable(
        name=variable_name + " Done?",
        variable_name=variable_name,
        expected_value=True,
        clearing_policy=py_trees.common.ClearingPolicy.ON_INITIALISE
    )
    set_flag = py_trees.blackboard.SetBlackboardVariable(
        name="Mark Done",
        variable_name=variable_name,
        variable_value=True
    )
    # If it's a sequence, don't double-nest it in a redundant manner
    if isinstance(behaviour, py_trees.composites.Sequence):
        behaviour.add_child(set_flag)
        sequence = behaviour
    else:
        sequence = py_trees.composites.Sequence(name="OneShot")
        sequence.add_children([behaviour, set_flag])

    subtree_root.add_children([check_flag, sequence])
    return subtree_root


def convert_json_to_transform(actor_dict):
    """
    Convert a JSON string to a CARLA transform
    """
    return carla.Transform(location=carla.Location(x=float(actor_dict['x']), y=float(actor_dict['y']),
                                                   z=float(actor_dict['z'])),
                           rotation=carla.Rotation(roll=0.0, pitch=0.0, yaw=float(actor_dict['yaw'])))

# NOTE（GJH): Select the scenario according to the proportion of each scenario
def selScenario(scenario_config: dict) -> str:
    """
    
    Select a scenario according to the proportion of each scenario

    Args:
        scenario_config: a dict of scenario definition config containing proportion in this Scenario

    Returns:
        selected_scenario: a string of selected scenario

    """
    try:
        scenarios = list(scenario_config.keys())
        scenario_proportion = []
        for scenario_name in scenarios:
            scenario_proportion.append(scenario_config[scenario_name]["proportion"])
        return np.random.choice(scenarios, 1, p=scenario_proportion).tolist()[0]
    except Exception as e:
        print("Select Scenario Error: ", e, "Using the first scenario in the config file.")
        scenarios = list(scenario_config.keys())
        print(scenarios)
        return scenarios[0]


def convert_json_to_actor(actor_dict):
    """
    Convert a JSON string to an ActorConfigurationData dictionary
    """
    node = ET.Element('waypoint')
    node.set('x', actor_dict['x'])
    node.set('y', actor_dict['y'])
    node.set('z', actor_dict['z'])
    node.set('yaw', actor_dict['yaw'])

    return ActorConfigurationData.parse_from_node(node, 'simulation')


def convert_transform_to_location(transform_vec):
    """
    Convert a vector of transforms to a vector of locations
    """
    location_vec = []
    for transform_tuple in transform_vec:
        location_vec.append((transform_tuple[0].location, transform_tuple[1]))

    return location_vec


class RouteScenario(BasicScenario):

    """
    Implementation of a RouteScenario, i.e. a scenario that consists of driving along a pre-defined route,
    along which several smaller scenarios are triggered
    """

    category = "RouteScenario"

    def __init__(self, world, config, debug_mode=0, criteria_enable=True, ego_vehicles_num=1,log_dir=None, scenario_parameter=None, scenario_v2x_data=None, trigger_distance=10):
        """
        Setup all relevant parameters and create scenarios along route

        Args:
            world: carla.libcarla.World
            config: srunner.scenarioconfigs.route_scenario_configuration.RouteScenarioConfiguration,
                    route information(name, town, trajectory, weather)
            ego_vehicles_num: int, number of communicating vehicles
            log_dir: str, directory to save log
            scenario information:
                {crazy_level,
                crazy_propotion,
                trigger_distance
                }

        """

        # load or initialize params
        self.config = config
        self.route = None
        self.sampled_scenarios_definitions = None
        self.ego_vehicles_num=ego_vehicles_num
        self.new_config_trajectory=None
        self.crazy_level = 0
        self.crazy_proportion = 0
        self.trigger_distance = trigger_distance
        self.sensor_tf_num = 0
        self.sensor_tf_list = []
        self.log_dir = log_dir

        
        # self.scenario_parameter = scenario_parameter
        # self.background_params = scenario_parameter.get('Background',{})

        self.route_scenario_dic = {}
        self.scenario_v2x_data = scenario_v2x_data
        # self.occlusion_pairs = occlusion_pairs

        # self.conflict_point = None
        # self.occludee_trace = None
        # self.occludee_dest = None

        # update waypoints and scenarios along the routes
        self._update_route(world, config, debug_mode>0)

        # set traffic sensors
        for j in range(self.sensor_tf_num):
            tf_sensor=TrafficLightSensor(config.save_path_root,j)
            self.sensor_tf_list.append(tf_sensor)
        self._init_tf_sensors()

        # spawn ego vehicles
        ego_vehicles = self._update_ego_vehicle(world)

        # 更新 ego 最大速度，根据道路限速设置
        # config.agent.config['control']['max_speed'] = (ego_vehicles[0].get_speed_limit() - 6) / 3.6
        print(f"ego 最大速度 : {config.agent.config['control']['max_speed']}")

        # update ego_num, for some ego may fail to spawn
        # self.ego_vehicles_num = len(ego_vehicles)

        self.list_scenarios = self._build_scenario_instances(world,
                                                    ego_vehicles,
                                                    self.sampled_scenarios_definitions,
                                                    timeout=self.timeout,
                                                    debug_mode=debug_mode>1)
    
        # vehicles=world.get_actors().filter('vehicle.*')
        # for key, value in self.scenario_v2x_data['vehcile_id'].items():
        #     print(key, value)
        # # print(self.scenario_v2x_data['vehcile_id'])
        # sys.exit()
        super(RouteScenario, self).__init__(name=config.name,
                                            ego_vehicles=ego_vehicles,
                                            config=config,
                                            world=world,
                                            debug_mode=debug_mode>1,
                                            terminate_on_failure=False,
                                            criteria_enable=criteria_enable)
        print('route_scenarios:',self.route_scenario_dic)

    def _get_multi_tf(self, trajectory, tf_num=1) -> List:
        """
        calculate the closest tfs and return them
        """
        decay_factor=0.5
        tf_list = []
        world = CarlaDataProvider.get_world()
        # lights_list is a list of all tfs
        lights_list = world.get_actors().filter("*traffic_light*")
        tf_tensor = torch.tensor([[light.get_transform().location.x,
                       light.get_transform().location.y,
                       light.get_transform().location.z 
                    ] for light in lights_list],dtype=float)
        # Find top k closest tfs
        dist_tensor=torch.zeros(tf_tensor.shape[0],dtype=float)
        for waypoint in trajectory[0]:
            waypoint_tensor=torch.tensor([waypoint.x,waypoint.y,waypoint.z] 
                                ,dtype=float).reshape(1,3).repeat(tf_tensor.shape[0],1)
            dist_tensor += ((tf_tensor-waypoint_tensor)**2).sum(dim=1,keepdim=False)*decay_factor
            decay_factor = decay_factor ** 2
        # get the idx of top k closest tfs
        _,idx=dist_tensor.topk(tf_num,
                                    largest=False,
                                    sorted=False)
        [tf_list.append(lights_list[idx[j].item()]) for j in range(tf_num)]
        return tf_list

    def _init_tf_sensors(self) -> None:
        """
        This function is to find the proper tf and set up sensors on it.
        """
        tf_list = self._get_multi_tf(self.get_new_config_trajectory().copy(), 
                                          tf_num=self.sensor_tf_num)
        for j in range(self.sensor_tf_num):
            self.sensor_tf_list[j].setup_sensors(tf_list[j])
        return

    def get_sensor_tf(self) -> List:
        return self.sensor_tf_list

    def _cal_multi_routes(self, world: carla.libcarla.World, config) -> List:
        """
        Given the waypoints of one route as anchors, computes waypoints that those ego vehicles will pass by around those anchors.
        Args:
            world: Carla world
            config:
                config.trajectory: list of carla.libcarla.Location, sparse waypoints list
        Returns:
            trajectory: trajectory[i] represents waypoints of the ith ego vehicle, trajectory[i] is list of carla.libcarla.Location
        
        Given config.trajectory[A(start point), B, C, ..., L(end point)]
        ego 0, ego 1, ego 2 will reach B, C, ..., L individually, but start at different location around A, like
        ////////////////////////////
        //      |       ||[ego 1]|        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |[ego 3]||[ego 0]|        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||[ego 2]|        //
        //      |       ||       |        //
            

        """
        trajectory=[]
        distance_gap_straight = 12
        distance_gap_left = 0
        distance_gap_right = 0
        distance_gap_rear = 0

        # trajectory's element is a list of waypoint, a carla.Location object
        trajectory.append(config.trajectory) 
        # initialize trajectory
        trajectory.extend([[] for _ in range(1,self.ego_vehicles_num)])

        # spawn_points is a list of carla.Transform
        spawn_points=world.get_map().get_spawn_points()
        spawn_tensor=torch.tensor([[spawn_point.location.x,
                       spawn_point.location.y,
                       spawn_point.location.z 
                    ] for spawn_point in spawn_points],dtype=float)

        # calculate waypoints via knn
        for point, waypoint in enumerate(trajectory[0]):
            waypoint_tensor=torch.tensor([waypoint.x,waypoint.y,waypoint.z] 
                                ,dtype=float).reshape(1,3).repeat(spawn_tensor.shape[0],1)
            dist_tensor=((spawn_tensor-waypoint_tensor)**2).sum(dim=1,keepdim=False)
            val,idx=dist_tensor.topk(7*self.ego_vehicles_num,
                                        largest=False,
                                        sorted=True
                                        )
            curk=0
            travel_distance_start = 12
            travel_distance_start_pre = 0
            travel_distance_start_rear = 12
            travel_distance_start_rear_pre = 0
            travel_distance_start_right = 10
            travel_distance_start_right_pre = 0
            travel_distance_start_left = 10
            travel_distance_start_left_pre = 0
            waypoint_start = None
            for k in range(1,self.ego_vehicles_num):
                if point == 0:
                    # curk+=1
                    for _ in range(curk, len(val)):
                        waypoint_carla = CarlaDataProvider.get_map().get_waypoint(waypoint)
                        location, travel_distance_start = get_location_in_distance_from_wp(waypoint_carla, travel_distance_start, direction='foward')
                        if abs(travel_distance_start_pre - travel_distance_start)<5.0:
                            waypoint_start_right = waypoint_carla.get_right_lane()
                            if waypoint_start_right:
                                location_right, travel_distance_start_right = get_location_in_distance_from_wp(waypoint_start_right, travel_distance_start_right, direction='foward')
                            
                            waypoint_start_left = waypoint_carla.get_left_lane()
                            if waypoint_start_left:
                                location_left, travel_distance_start_left = get_location_in_distance_from_wp(waypoint_start_left, travel_distance_start_left, direction='rear')
                            
                            location_rear, travel_distance_start_rear = get_location_in_distance_from_wp(waypoint_carla, travel_distance_start_rear, direction='rear')

                            if abs(travel_distance_start_right-travel_distance_start_right_pre)>7.0 \
                                and (not(waypoint_start_right is None or waypoint_start_right.lane_type == carla.LaneType.Sidewalk\
                                    or waypoint_start_right.lane_type == carla.LaneType.Shoulder)):
                                trajectory[k].append(location_right)
                                print("ego{} located at right".format(k))
                                travel_distance_start_right_pre = travel_distance_start_right
                                travel_distance_start_right += distance_gap_right
                                break

                            elif abs(travel_distance_start_rear-travel_distance_start_rear_pre)>8.0:
                                trajectory[k].append(location_rear)
                                print("ego{} located at rear".format(k))
                                travel_distance_start_rear_pre = travel_distance_start_rear
                                travel_distance_start_rear += distance_gap_rear
                                break                                    
                            elif abs(travel_distance_start_left-travel_distance_start_left_pre)>3.0 \
                                and (not(waypoint_start_left is None or waypoint_start_left.lane_type == carla.LaneType.Sidewalk\
                                    or waypoint_start_left.lane_type == carla.LaneType.Shoulder)):                         
                                trajectory[k].append(location_left)
                                print("ego{} located at left".format(k))
                                travel_distance_start_left_pre = travel_distance_start_left
                                travel_distance_start_left += distance_gap_left
                                break
                            else :
                                while min([spawn_points[idx[curk]].location.distance(trajectory[kk-1][0]) for kk in range(1,k+1)]) <20 and curk<len(idx)-2:
                                        curk += 1
                                trajectory[k].append(spawn_points[idx[curk]].location)
                                curk = (curk + 1)%len(idx)
                                print("ego{} located at the closest spawn point".format(k))
                                break
                        else:
                            trajectory[k].append(location)
                            print("ego{} located at forward".format(k))
                            travel_distance_start_pre = travel_distance_start 
                            travel_distance_start  += distance_gap_straight
                            break 
                else:
                    if val[curk]>5.0:
                        trajectory[k].append(waypoint)
                    else:
                        trajectory[k].append(spawn_points[idx[curk]].location)
                        curk = (curk + 1)%len(idx)
        self.new_config_trajectory=trajectory.copy()
        return trajectory

    def _cal_multi_routes_for_parallel_driving(self, world, config):
        """
        Make cars drive in parallel from the start
        """
        trajectory=[]
        # trajectory's element is a list of waypoint, a carla.Location object
        trajectory.append(config.trajectory) 
        # initialize trajectory
        trajectory.extend([[] for _ in range(1,self.ego_vehicles_num)])

        # spawn_points is a list of carla.Transform
        spawn_points=world.get_map().get_spawn_points()
        spawn_tensor=torch.tensor([[spawn_point.location.x,
                       spawn_point.location.y,
                       spawn_point.location.z 
                    ] for spawn_point in spawn_points],dtype=float)

        # calculate waypoints via knn
        for point, waypoint in enumerate(trajectory[0]):
            waypoint_tensor=torch.tensor([waypoint.x,waypoint.y,waypoint.z] 
                                ,dtype=float).reshape(1,3).repeat(spawn_tensor.shape[0],1)
            dist_tensor=((spawn_tensor-waypoint_tensor)**2).sum(dim=1,keepdim=False)
            val,idx=dist_tensor.topk(7*self.ego_vehicles_num,
                                        largest=False,
                                        sorted=True
                                        )
            curk=0

            waypoint_carla = CarlaDataProvider.get_map().get_waypoint(waypoint)
            waypoint_start_right = waypoint_carla.get_right_lane()

            # record lane in this row
            lane_list = []
            lane_list.append(waypoint)
            max_lane_num = 20
            # record lane on the right
            for lane in range(max_lane_num):
                waypoint_lane_changed = waypoint_carla.get_right_lane()
                if waypoint_lane_changed.lane_type == carla.LaneType.Driving:
                    lane_list.insert(0,waypoint_lane_changed)
                else:
                    break
            # record lane on the left
            for lane in range(max_lane_num):
                waypoint_lane_changed = waypoint_carla.get_left_lane()
                if waypoint_lane_changed.lane_type == carla.LaneType.Driving:
                    lane_list.append(waypoint_lane_changed)
                else:
                    break

            print('initial lane num:', len(lane_list))


            for k in range(1,self.ego_vehicles_num):
                if point == 0:
                    trajectory[k].append(lane_list[k].transform.location)

                else:
                    if val[curk]>5.0:
                        trajectory[k].append(waypoint)
                    else:
                        # _route_distance += travel_distance_route
                        # location, travel_distance_route = get_location_in_distance_from_wp(waypoint_carla, _start_distance)
                        trajectory[k].append(spawn_points[idx[curk]].location)
                        curk = (curk + 1)%len(idx)
        # route = open("route.txt",'w')
        # route.write(str(trajectory))
        self.new_config_trajectory=trajectory.copy()
        return trajectory

    def get_new_config_trajectory(self):
        return self.new_config_trajectory

    def draw_route(self):
        """
        draw waypoints coordinates from self.route
        """
        import matplotlib
        matplotlib.use('Agg')
        fig = plt.figure(dpi=400)
        colors = ['tab:red','tab:blue','tab:orange', 'tab:purple','tab:green']
        center_x = self.route[0][0][0].location.x
        center_y = self.route[0][0][0].location.y
        for i in range(len(self.route)):
            for j in range(len(self.route[i])):
                point_x = self.route[i][j][0].location.x - center_x + 1*i
                point_y = self.route[i][j][0].location.y - center_y + 1*i
                if j==0:
                    plt.scatter(point_x, point_y, s=50, c=colors[i], label='ego{}'.format(i))
                    plt.text(point_x+0.1, point_y+0.1, 'ego{} start'.format(i))
                elif j==(len(self.route[i])-1):
                    plt.scatter(point_x, point_y, s=50, c=colors[i])
                    plt.text(point_x+0.1, point_y+2*(i+1), 'ego{} end'.format(i))
                else:
                    plt.scatter(point_x, point_y, s=20, c=colors[i])
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(self.log_dir,'point_coordinates.png'))
        plt.close()

    def _update_route(self, world, config, debug_mode):
        """
        Update the input route, i.e. refine waypoint list, and extract possible scenario locations

        Parameters:
            world: CARLA world
            config: Scenario configuration (RouteConfiguration)
        Main target variable:
            self.route: trajectory plan to reach for each ego vehicle
            self.sampled_scenarios_definitions: scenarios will be triggered on each ego vehicle's route
        """

        # Transform the scenario file into a dictionary, defines possible trigger position for each type of scenario 
        # world_annotations = RouteParser.parse_annotations_file(config.scenario_file)

        # generate trajectory for ego-vehicles
        # trajectory's element is a list of waypoint(carla.Location object)
        trajectory = self._cal_multi_routes(world, config)

        # 生成冲突场景前的位置
        elevate_waypoint = world.get_map().get_waypoint(trajectory[0][0])
        elevate_waypoint_refresh = get_waypoint_before_distance(elevate_waypoint, 7)
        print("ego位置更新:{}".format(elevate_waypoint_refresh.transform))
        # scenario_trigger_position = get_waypoint_before_distance(elevate_waypoint, 5)
        # scenario_trigger_position = elevate_waypoint_refresh
        self.scenario_v2x_data['trigger_position_one'] = elevate_waypoint_refresh.transform
        self.scenario_v2x_data['trigger_position_two'] = elevate_waypoint.transform
        print("场景 一阶段 触发点:{}".format(elevate_waypoint_refresh.transform))
        trajectory[0][0] = elevate_waypoint_refresh.transform.location
        gps_route=[]
        route=[]

        # prepare route's trajectory (interpolate and add the GPS route)
        for i, tr in enumerate(trajectory):
            # print(f"测试: {tr}")
            # tr is a list of waypoint, each a carla.Location object

            gps, r, grp= interpolate_trajectory(world, tr)
            # ego_path_curvature = calculate_route_curvature(r) # 计算路线曲率
            # 计算被遮挡actor最佳轨迹

             #### 更新occluder的起始位置并配置路线
            if self.scenario_v2x_data['occluder_transform']:
                occluder_waypoint = world.get_map().get_waypoint(self.scenario_v2x_data['occluder_transform'].location,
                                                                # project_to_road=True,
                                                                lane_type=carla.LaneType.Any,) # 场景开始位置
                
                # occluder_previou_waypoint = get_waypoint_before_distance(occluder_waypoint, distance = int(self.scenario_v2x_data['occluder_speed']))  #  起始位置
                occluder_previou_waypoint = get_waypoint_before_distance(occluder_waypoint, distance = 2) 
                occluder_previou_waypoint = occluder_waypoint
                # world.debug.draw_point(occluder_waypoint.transform.location, size=0.2, color=carla.Color(r=255, g=255, b=0), life_time=5000.0)
                # world.debug.draw_point(occluder_previou_waypoint.transform.location, size=0.2, color=carla.Color(r=255, g=255, b=0), life_time=5000.0)
                
                occluder_next_waypoint = world.get_map().get_waypoint(self.scenario_v2x_data['occluder_transform_end'].location) # 终点位置
                # world.debug.draw_point(occluder_next_waypoint.transform.location, size=0.2, color=carla.Color(r=255, g=255, b=0), life_time=5000.0)

                self.scenario_v2x_data['occluder_transform'] = occluder_previou_waypoint.transform # 更新
                occluder_trace = get_route(grp, occluder_previou_waypoint.transform.location, occluder_next_waypoint.transform.location)
                self.scenario_v2x_data['occluder_trace'] = occluder_trace
                # draw_path(world, occluder_trace, carla.Color(r=255, g=255, b=0))

                # 更新occludee的起始位置并配置路线
                if 'walk' in self.scenario_v2x_data['occludee_blueprint_name'] or 'crossbike' in self.scenario_v2x_data['occludee_blueprint_name']:
                    occludee_previou_transform = get_location_before_distance_geom(self.scenario_v2x_data['occludee_transform'], distance = int(self.scenario_v2x_data['occludee_speed']))
                    self.scenario_v2x_data['occludee_transform'] = occludee_previou_transform  # 更新
                    occludee_trace = generate_pedestrian_trace(occludee_previou_transform.location, self.scenario_v2x_data['occludee_transform_end'].location)
                    self.scenario_v2x_data['occludee_trace'] = occludee_trace
                else :
                    occludee_waypoint = world.get_map().get_waypoint(self.scenario_v2x_data['occludee_transform'].location) # 静态位置
                    # occludee_previou_waypoint = get_waypoint_before_distance(occludee_waypoint, distance = int(self.scenario_v2x_data['occludee_speed']))  # 动态 起始位置
                    occludee_previou_waypoint = get_waypoint_before_distance(occludee_waypoint, distance = 2)  # 动态 起始位置
                    self.scenario_v2x_data['occludee_transform'] = occludee_previou_waypoint.transform  # 更新
                    self.scenario_v2x_data['occludee_transform'] = occludee_previou_waypoint.transform  # 更新
                    conflict_point = self.scenario_v2x_data['conflict_point']
                    occludee_dest = world.get_map().get_waypoint(self.scenario_v2x_data['occludee_transform_end'].location) # 终点位置
                    # world.debug.draw_point(occludee_dest.transform.location, size=0.2, color=carla.Color(r=0, g=0, b=255), life_time=5000.0)
                    occludee_trace = get_route(grp, occludee_waypoint.transform.location, self.scenario_v2x_data['occludee_transform_end'].location)
                    self.scenario_v2x_data['occludee_trace'] = occludee_trace
                    self.scenario_v2x_data['occludee_dest'] = occludee_dest
                # draw_path(world, occludee_trace, carla.Color(r=255, g=0, b=0))

                # self.scenario_v2x_data['npc_list'] = []
                a_i = 0
                for actor in self.scenario_v2x_data['npc_transform_list']:
                    a_i += 1
                    _, type_id, actor_transform, actor_transform_end = actor
                    actor_waypoint = world.get_map().get_waypoint(actor_transform.location) # 静态位置
                    actor_dest = world.get_map().get_waypoint(actor_transform_end.location) # 终点位置
                    actor_trace = get_route(grp, actor_waypoint.transform.location, actor_dest.transform.location)
                    actor.append(actor_trace)
                    # draw_path(world, actor_trace, carla.Color(r=0, g=0, b=244))

                # 写入触发场景到冲突点的路段
                ego_trace = []
                for index, wp in enumerate(r):
                    wp_x = round(wp[0].location.x, 2)
                    wp_y = round(wp[0].location.y, 2)
                    ego_trace.append((wp[0].location.x, wp[0].location.y))
                
                self.scenario_v2x_data['ego_trace'] = ego_trace
                

            gps_route.append(gps)
            route.append(r)
            print('load scenarios for ego{}'.format(i))
            # potential_scenarios_definition, _ = RouteParser.scan_route_for_scenarios(
            #     config.town, r, world_annotations)
            # potential_scenarios_definitions.append(potential_scenarios_definition)
        # print(potential_scenarios_definitions)
        # self.route is a list of ego_vehicles' routes
        self.route = route
        if self.log_dir is not None:
            # plot waypoints coordinates
            self.draw_route()
        CarlaDataProvider.set_ego_vehicle_route([convert_transform_to_location(self.route[j]) for j in range(self.ego_vehicles_num)])
        # 将全局规划的路线传给 Agent
        config.agent.set_global_plan(gps_route, self.route)


        # Timeout of each ego_vehicle in scenario in seconds
        self.timeout = self._estimate_route_timeout()

        # Print route in debug mode
        if debug_mode:
            [self._draw_waypoints(world, self.route[j], vertical_shift=0.5, persistency=50000.0) for j in range(self.ego_vehicles_num)]

    def _update_ego_vehicle(self, world) -> List:
        """
        Set/Update the start position of the ego_vehicles
        Returns:
            ego_vehicles (list): list of ego_vehicles.
        """
        # move ego vehicles to correct position
        ego_vehicles=[]
        for j in range(self.ego_vehicles_num):
            elevate_transform = self.route[j][0][0]
            # ego vehicle will float in the air at a height of 0.5m in the first frame
            elevate_transform.location.z += (0.5)
            print("ego id:{}".format(j))
            print("ego_transform:{}".format(elevate_transform))
            # elevate_waypoint = world.get_map().get_waypoint(elevate_transform.location)
            # elevate_waypoint_refresh = get_waypoint_before_distance(elevate_waypoint, 30)
            # print("更新ego_transform:{}".format(elevate_waypoint_refresh.transform))

            ego_vehicle = CarlaDataProvider.request_new_actor('vehicle.lincoln.mkz_2017',
                                                            elevate_transform,
                                                            rolename='hero_{}'.format(j))
            print(f"ego_vehicle_id: {ego_vehicle.id}")
            extent_z = ego_vehicle.bounding_box.extent.z 
            vehicle_height = 2 * extent_z
            # print(f"ego高度: {vehicle_height}")
            ego_vehicles.append(ego_vehicle)

            # set the spectator location above the first ego vehicle
            if j==0:
                spectator = CarlaDataProvider.get_world().get_spectator()
                ego_trans = ego_vehicle.get_transform()
                spectator.set_transform(carla.Transform(ego_trans.location + carla.Location(z=40),
                                                            carla.Rotation(pitch=-90)))
        # sys.exit()
        return ego_vehicles

    def _estimate_route_timeout(self):
        """
        Estimate the duration of the route
        """
        route_length = 0.0  # in meters

        prev_point = self.route[0][0][0]
        for current_point, _ in self.route[0][1:]:
            dist = current_point.location.distance(prev_point.location)
            route_length += dist
            prev_point = current_point

        return int(SECONDS_GIVEN_PER_METERS * route_length + INITIAL_SECONDS_DELAY)

    # pylint: disable=no-self-use
    def _draw_waypoints(self, world, waypoints, vertical_shift, persistency=-1):
        """
        Draw a list of waypoints at a certain height given in vertical_shift.
        """
        # print(f"全局规划的waypoints_len: {len(waypoints)}")
        for w in waypoints:
            wp = w[0].location + carla.Location(z=vertical_shift)

            color = carla.Color(0, 255, 0) # Green
            size = 0.1

            world.debug.draw_point(wp, size=size, color=color, life_time=persistency)

        world.debug.draw_point(waypoints[0][0].location + carla.Location(z=vertical_shift), size=0.2,
                               color=carla.Color(0, 0, 255), life_time=persistency)
        world.debug.draw_point(waypoints[-1][0].location + carla.Location(z=vertical_shift), size=0.2,
                               color=carla.Color(255, 0, 0), life_time=persistency)


    def _build_scenario_instances(self, world, ego_vehicles, scenario_definitions,
                                  scenarios_per_tick=5, timeout=300, debug_mode=False) -> List:
        """
        Based on the parsed route and possible scenarios, build all the scenario classes.
        Args:
            world: Carla world
            ego_vehicles: list of Carla vehicle
        Returns:
            scenario_instance_vecs: scenario_instance_vecs[j] represents a list of scenario instance to meet with the jth ego vehicle
        """

        scenario_instance_vec = []


        # Get the class possibilities for this scenario number
        # TODO(gjh): USE REGISTRY TO DEFINE SCENARIOS
        # scenario_type =  self.scenario_v2x_data['id'].rsplit('_', 1)[0] # 右边开始分割
        scenario_type =  self.scenario_v2x_data['id'].split('_', 1)[0]
        # scenario_class = NUMBER_CLASS_TRANSLATION[scenario_type]
        scenario_class = NUMBER_CLASS_TRANSLATION["Scenario4"]

        # Create the other actors that are going to appear
        # if definition['other_actors'] is not None:
        #     list_of_actor_conf_instances = self._get_actors_instances(definition['other_actors'])

        list_of_actor_conf_instances = []

        '''
        # Create an actor configuration for the ego-vehicle trigger position
        waypoint_info = self.scenario_v2x_data['actor_list'][0]['waypoint']
        x, y, z = waypoint_info['coord']
        
        # 将从场景文件读取的 OpenDRIVE 坐标和朝向(heading) 转换为 CARLA 使用的 Transform 对象（包含位置和旋转信息）
        egoactor_trigger_position = opendrive_to_carla_transform(
            x, y, z, waypoint_info['heading']
        )
        
        print(f"场景触发点: {egoactor_trigger_position}")
        world.debug.draw_point(egoactor_trigger_position.location + carla.Location(z=2), size=0.2, color=carla.Color(0, 255, 255), life_time=100000)
        world.debug.draw_string(egoactor_trigger_position.location + carla.Location(z=2), scenario_type, draw_shadow=False,
                                color=carla.Color(0, 0, 255), life_time=100000, persistent_lines=True)
        '''
        # world.debug.draw_point(self.scenario_v2x_data['conflict_trigger_position'].location + carla.Location(z=2), size=0.2, color=carla.Color(0, 255, 255), life_time=100000)
        # world.debug.draw_string(self.scenario_v2x_data['conflict_trigger_position'].location + carla.Location(z=2), scenario_type+"_2", draw_shadow=False,
        #                         color=carla.Color(0, 0, 255), life_time=100000, persistent_lines=True)
        
        world.debug.draw_point(self.scenario_v2x_data['trigger_position_two'].location + carla.Location(z=2), size=0.2, color=carla.Color(0, 255, 255), life_time=100000)
        world.debug.draw_string(self.scenario_v2x_data['trigger_position_two'].location + carla.Location(z=2), "trigger_position_one", draw_shadow=False,
                                color=carla.Color(0, 0, 255), life_time=100000, persistent_lines=True)


        scenario_configuration = ScenarioConfiguration()
        scenario_configuration.other_actors = list_of_actor_conf_instances
        # scenario_configuration.trigger_points = [egoactor_trigger_position]
        scenario_configuration.trigger_points = [self.scenario_v2x_data['trigger_position_one']]
        scenario_configuration.subtype = None
        scenario_configuration.ego_vehicle = ActorConfigurationData('vehicle.lincoln.mkz_2017',
                                                                    ego_vehicles[0].get_transform(),
                                                                    'hero_{}'.format(0))
        route_var_name = "ScenarioRouteNumber{}".format(0)
        scenario_configuration.route_var_name = route_var_name
        # try:
        # 创建场景
        scenario_instance = scenario_class(world, 
                                        [ego_vehicles[0]], 
                                        scenario_configuration,
                                        criteria_enable=False, 
                                        scenario_v2x_data = self.scenario_v2x_data, 
                                        # occlusion_pairs = self.occlusion_pairs, 
                                        timeout=timeout)
        # Do a tick every once in a while to avoid spawning everything at the same time
        if CarlaDataProvider.is_sync_mode():
            world.tick()
        else:
            world.wait_for_tick()
        # except Exception as e:
        #     print("Skipping scenario '{}' due to setup error: {}".format(self.scenario_v2x_data['id'], e))
        print(scenario_configuration.ego_vehicle)
        # sys.exit()
        scenario_instance_vec.append(scenario_instance)

        return scenario_instance_vec

    def _get_actors_instances(self, list_of_antagonist_actors):
        """
        Get the full list of actor instances.
        """

        def get_actors_from_list(list_of_actor_def):
            """
                Receives a list of actor definitions and creates an actual list of ActorConfigurationObjects
            """
            sublist_of_actors = []
            for actor_def in list_of_actor_def:
                sublist_of_actors.append(convert_json_to_actor(actor_def))

            return sublist_of_actors

        list_of_actors = []
        # Parse vehicles to the left
        if 'front' in list_of_antagonist_actors:
            list_of_actors += get_actors_from_list(list_of_antagonist_actors['front'])

        if 'left' in list_of_antagonist_actors:
            list_of_actors += get_actors_from_list(list_of_antagonist_actors['left'])

        if 'right' in list_of_antagonist_actors:
            list_of_actors += get_actors_from_list(list_of_antagonist_actors['right'])

        return list_of_actors

    # pylint: enable=no-self-use

    def _initialize_actors(self, config):
        """
        Set other_actors to the superset of all scenario actors
        """
        # Add all the actors of the specific scenarios to self.other_actors
        for scenario in self.list_scenarios:
            self.other_actors.extend(scenario.other_actors)

    def _create_behavior(self):
        """
        Basic behavior do nothing, i.e. Idle
        """
        scenario_trigger_distance = 1.5  # Max trigger distance between route and scenario
        # behavior = []
        
        behavior_tmp = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)

        subbehavior = py_trees.composites.Parallel(name="Behavior",
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)

        scenario_behaviors = []
        blackboard_list = []
        list_scenarios = self.list_scenarios
        for i, scenario in enumerate(list_scenarios):
            if scenario.scenario.behavior is not None:
                route_var_name = scenario.config.route_var_name

                if route_var_name is not None:
                    scenario_behaviors.append(scenario.scenario.behavior)
                    blackboard_list.append([scenario.config.route_var_name,
                                            scenario.config.trigger_points[0].location])
                else:
                    name = "{} - {}".format(i, scenario.scenario.behavior.name)
                    oneshot_idiom = oneshot_behavior(
                        name=name,
                        variable_name=name,
                        behaviour=scenario.scenario.behavior)
                    scenario_behaviors.append(oneshot_idiom)

        # Add behavior that manages the scenarios trigger conditions
        scenario_triggerer = ScenarioTriggerer(
            self.ego_vehicles[0],
            self.route[0],
            blackboard_list,
            scenario_trigger_distance,
            repeat_scenarios=False
        )

        subbehavior.add_child(scenario_triggerer)  # make ScenarioTriggerer the first thing to be checked
        subbehavior.add_children(scenario_behaviors)
        subbehavior.add_child(Idle())  # The behaviours cannot make the route scenario stop
        behavior_tmp.add_child(subbehavior)
        # behavior.append(behavior_tmp)

        return behavior_tmp

    def _create_test_criteria(self):
        criteria = []
        route = convert_transform_to_location(self.route[0])

        collision_criterion = CollisionTest(self.ego_vehicles[0], terminate_on_failure=True)
        route_criterion = InRouteTest(self.ego_vehicles[0],
                                    route=route,
                                    offroad_max=30,
                                    terminate_on_failure=True)      
        completion_criterion = RouteCompletionTest(self.ego_vehicles[0], route=route)
        outsidelane_criterion = OutsideRouteLanesTest(self.ego_vehicles[0], route=route)
        blocked_criterion = ActorSpeedAboveThresholdTest(self.ego_vehicles[0],
                                                        speed_threshold=0.5,
                                                        below_threshold_max_time=30.0,
                                                        terminate_on_failure=True,
                                                        name="AgentBlockedTest")
        criteria.append(completion_criterion)
        criteria.append(outsidelane_criterion)
        criteria.append(collision_criterion)
        criteria.append(route_criterion)
        criteria.append(blocked_criterion)
            
        return criteria

    def __del__(self):
        """
        Remove all actors upon deletion
        """
        self.remove_all_actors()
