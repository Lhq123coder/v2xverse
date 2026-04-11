#!/usr/bin/env python

# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
Module used to parse all the route and scenario configuration parameters.
"""
from collections import OrderedDict
import json
import math
import xml.etree.ElementTree as ET
from typing import List

import carla
from agents.navigation.local_planner import RoadOption
from srunner.scenarioconfigs.route_scenario_configuration import RouteScenarioConfiguration
from leaderboard.utils.intersect_trace import get_transform

# TODO  check this threshold, it could be a bit larger but not so large that we cluster scenarios.
TRIGGER_THRESHOLD = 2.0  # Threshold to say if a trigger position is new or repeated, works for matching positions
TRIGGER_ANGLE_THRESHOLD = 10  # Threshold to say if two angles can be considering matching when matching transforms.

# for loading predefined weathers while parsing routes
WEATHERS = {
        '1': carla.WeatherParameters.ClearNoon,
        '2': carla.WeatherParameters.ClearSunset,
        '3': carla.WeatherParameters.CloudyNoon,
        '4': carla.WeatherParameters.CloudySunset,
        '5': carla.WeatherParameters.WetNoon,
        '6': carla.WeatherParameters.WetSunset,
        '7': carla.WeatherParameters.MidRainyNoon,
        '8': carla.WeatherParameters.MidRainSunset,
        '9': carla.WeatherParameters.WetCloudyNoon,
        '10': carla.WeatherParameters.WetCloudySunset,
        '11': carla.WeatherParameters.HardRainNoon,
        '12': carla.WeatherParameters.HardRainSunset,
        '13': carla.WeatherParameters.SoftRainNoon,
        '14': carla.WeatherParameters.SoftRainSunset,
}



'''
读取和理解定义好的路线文件（.xml）和场景标注文件（.json），并将这些静态的配置文件转换成程序可以理解和使用的对象结构。
'''
class RouteParser(object):

    """
    Pure static class used to parse all the route and scenario configuration parameters.
    """

    @staticmethod
    def parse_annotations_file(annotation_filename):
        """
        Return the annotations of which positions where the scenarios are going to happen.
        :param annotation_filename: the filename for the anotations file
        :return:
        解析并返回一个包含所有可能场景触发位置的字典。
        """
        with open(annotation_filename, 'r') as f:
            annotation_dict = json.loads(f.read(), object_pairs_hook=OrderedDict)

        final_dict = OrderedDict()

        for town_dict in annotation_dict['available_scenarios']:
            final_dict.update(town_dict)

        return final_dict  # the file has a current maps name that is an one element vec

    # add
    @staticmethod
    def parse_sceario_v2x_file(scenarios_v2x):
        """
        Return the annotations of which positions where the scenarios are going to happen.
        :param annotation_filename: the filename for the anotations file
        :return:
        解析并返回一个包含所有可能场景触发位置的字典。
        """
        with open(scenarios_v2x, 'r') as f:
            scenarios_v2x_dict = json.loads(f.read(), object_pairs_hook=OrderedDict)

        return scenarios_v2x_dict['scenes'][0]

    @staticmethod
    def parse_routes_file(route_filename, scenario_file, scenario_v2x_data=None, single_route=None):
        """
        解析XML文件，返回一个包含所有路线配置的列表。
        Returns a list of route elements.
        :param route_filename: the path to a set of routes.
        :param single_route: If set, only this route shall be returned
        :return: List of dicts containing the waypoints, id and town of the routes
        """

        list_route_descriptions = []
        # tree = ET.parse(route_filename)
        # 遍历XML树中的所有 "route" 标签。
        # for route in tree.iter("route"):

            # route_id = route.attrib['id']
            # if single_route and route_id != single_route:
            #     continue

        ####### 获取场景 的起点， 终点，occludee 和 occluder ######
        # 起点

        new_config = RouteScenarioConfiguration()
        # new_config.town = route.attrib['town']
        new_config.town = scenario_v2x_data['town_name']
        new_config.name = "RouteScenario_{}".format(scenario_v2x_data['id'])
        new_config.weather = RouteParser.parse_scen_weather(scenario_v2x_data) # default: parse_weather(route)
        
        new_config.scenario_file = scenario_file


        waypoint_info = scenario_v2x_data['actor_list'][0]['waypoint']
        '''
        x, y, z = waypoint_info['coord']
        trigger_position = opendrive_to_carla_transform(
            x, y, z, waypoint_info['heading']
        )
        '''
        # end_point_list = scenario_v2x_data['end_point']
        trigger_position = get_transform(waypoint_info)
        end_position = get_transform(scenario_v2x_data['actor_list'][0]['end_point'])
        print(f"场景触发点, 结束点: {trigger_position, end_position}")
        scenario_v2x_data['trigger_position'] = trigger_position

        # 遮挡 and 被遮挡
        occluder_data_id = scenario_v2x_data['occluder_id']
        occluder_info = scenario_v2x_data['actor_list'][occluder_data_id]
        if "virtual" not in occluder_info['type_id']:
            occluder_transform = get_transform(occluder_info['waypoint'])
            scenario_v2x_data['occluder_transform'] = occluder_transform
            scenario_v2x_data['occluder_speed'] = occluder_info['speed']
            scenario_v2x_data['occluder_transform_end'] = get_transform(scenario_v2x_data['actor_list'][occluder_data_id]['end_point'])
            scenario_v2x_data['occluder_blueprint_name'] = occluder_info['type_id']
        else: 
            scenario_v2x_data['occluder_transform'] = None
        occludee_data_id = scenario_v2x_data['occludee_id']
        occludee_info = scenario_v2x_data['actor_list'][occludee_data_id]
        occludee_transform = get_transform(occludee_info['waypoint'])
        scenario_v2x_data['occludee_transform'] = occludee_transform
        scenario_v2x_data['occludee_speed'] = occludee_info['speed']
        scenario_v2x_data['occludee_transform_end'] = get_transform(scenario_v2x_data['actor_list'][occludee_data_id]['end_point'])
        scenario_v2x_data['occludee_blueprint_name'] = occludee_info['type_id']

        scenario_v2x_data['npc_transform_list'] = []
        for actor in scenario_v2x_data['actor_list']:
            # actor_id = actor['id']
            if actor['id'] not in [0, occludee_data_id, occluder_data_id]:
                actor_speed = actor['speed']
                actor_transform = get_transform(actor['waypoint']) # 静态位置
                actor_transform_end = get_transform(actor['end_point']) # 静态位置
                scenario_v2x_data['npc_transform_list'].append([actor_speed, actor['type_id'], 
                                                                actor_transform, actor_transform_end])


        #################################
        # 初始化一个空列表，用于存储这条路线的所有航点（waypoint 的key的信息）。
        waypoint_list = []  # the list of waypoints that can be found on this route
        if trigger_position is not None:
            waypoint_list.append(trigger_position.location)
            waypoint_list.append(end_position.location)

        print(waypoint_list)

        # print(f"ego起点: {waypoint_list[0]}")
        # 将解析出的航点列表赋值给配置对象的 'trajectory' 属性。
        new_config.trajectory = waypoint_list

        list_route_descriptions.append(new_config)

        return list_route_descriptions

    @staticmethod
    def parse_scen_weather(scen):
        """
        Returns one of the 14 preset weather condition. If the route
        has no weather attribute, the default one is triggered.
        """

        if 'weather' not in scen:
            weather = carla.WeatherParameters(sun_altitude_angle=70, cloudiness=30)
        else:
            weather = WEATHERS[scen['weather']]

        return weather

    @staticmethod
    def parse_weather(route):
        """
        Returns a carla.WeatherParameters with the corresponding weather for that route. If the route
        has no weather attribute, the default one is triggered.
        """

        route_weather = route.find("weather")

        if route_weather is None:

            weather = carla.WeatherParameters(sun_altitude_angle=70, cloudiness=30)

        else:
            weather = carla.WeatherParameters()
            for weather_attrib in route.iter("weather"):

                if 'cloudiness' in weather_attrib.attrib:
                    weather.cloudiness = float(weather_attrib.attrib['cloudiness']) 
                if 'precipitation' in weather_attrib.attrib:
                    weather.precipitation = float(weather_attrib.attrib['precipitation'])
                if 'precipitation_deposits' in weather_attrib.attrib:
                    weather.precipitation_deposits =float(weather_attrib.attrib['precipitation_deposits'])
                if 'wind_intensity' in weather_attrib.attrib:
                    weather.wind_intensity = float(weather_attrib.attrib['wind_intensity'])
                if 'sun_azimuth_angle' in weather_attrib.attrib:
                    weather.sun_azimuth_angle = float(weather_attrib.attrib['sun_azimuth_angle'])
                if 'sun_altitude_angle' in weather_attrib.attrib:
                    weather.sun_altitude_angle = float(weather_attrib.attrib['sun_altitude_angle'])
                if 'wetness' in weather_attrib.attrib:
                    weather.wetness = float(weather_attrib.attrib['wetness'])
                if 'fog_distance' in weather_attrib.attrib:
                    weather.fog_distance = float(weather_attrib.attrib['fog_distance'])
                if 'fog_density' in weather_attrib.attrib:
                    weather.fog_density = float(weather_attrib.attrib['fog_density'])
                if 'fog_falloff' in weather_attrib.attrib:
                    weather.fog_falloff = float(weather_attrib.attrib['fog_falloff'])

        return weather

    @staticmethod
    def parse_preset_weather(route):
        """
        Returns one of the 14 preset weather condition. If the route
        has no weather attribute, the default one is triggered.
        """

        if 'weather' not in route.attrib:
            weather = carla.WeatherParameters(sun_altitude_angle=70, cloudiness=30)
        else:
            weather = WEATHERS[route.attrib['weather']]

        return weather

    @staticmethod
    def check_trigger_position(new_trigger: OrderedDict, existing_triggers: OrderedDict):
        """
        Check if this trigger position already exists or if it is a new one.
        :param new_trigger:
        :param existing_triggers:
        :return:
        """

        for trigger_id in existing_triggers.keys():
            trigger = existing_triggers[trigger_id]
            dx = trigger['x'] - new_trigger['x']
            dy = trigger['y'] - new_trigger['y']
            distance = math.sqrt(dx * dx + dy * dy)

            dyaw = (trigger['yaw'] - new_trigger['yaw']) % 360
            if distance < TRIGGER_THRESHOLD \
                and (dyaw < TRIGGER_ANGLE_THRESHOLD or dyaw > (360 - TRIGGER_ANGLE_THRESHOLD)):
                return trigger_id

        return None

    @staticmethod
    def convert_waypoint_float(waypoint):
        """
        Convert waypoint values to float
        """
        waypoint['x'] = float(waypoint['x'])
        waypoint['y'] = float(waypoint['y'])
        waypoint['z'] = float(waypoint['z'])
        waypoint['yaw'] = float(waypoint['yaw'])

    @staticmethod
    def match_world_location_to_route(world_location: OrderedDict, route_description: List):
        """
        We match this location to a given route.
            world_location: trigger point
            route_description: list of waypoints
        Return:
            The first waypoint that is close enough to the trigger point or None
        """
        def match_waypoints(waypoint1, wtransform):
            """
            Check if waypoint1 and wtransform are similar
            """
            dx = float(waypoint1['x']) - wtransform.location.x
            dy = float(waypoint1['y']) - wtransform.location.y
            dz = float(waypoint1['z']) - wtransform.location.z
            dpos = math.sqrt(dx * dx + dy * dy + dz * dz)

            dyaw = (float(waypoint1['yaw']) - wtransform.rotation.yaw) % 360

            return dpos < TRIGGER_THRESHOLD \
                and (dyaw < TRIGGER_ANGLE_THRESHOLD or dyaw > (360 - TRIGGER_ANGLE_THRESHOLD))

        match_position = 0
        # TODO this function can be optimized to run on Log(N) time
        for route_waypoint in route_description:
            if match_waypoints(world_location, route_waypoint[0]):
                return match_position
            match_position += 1

        return None

    @staticmethod
    def get_scenario_type(scenario, match_position, trajectory):
        """
        Some scenarios have different types depending on the route.
        :param scenario: the scenario name
        :param match_position: the matching position for the scenarion
        :param trajectory: the route trajectory the ego is following
        :return: tag representing this subtype

        Also used to check which are not viable (Such as an scenario
        that triggers when turning but the route doesnt')
        WARNING: These tags are used at:
            - VehicleTurningRoute
            - SignalJunctionCrossingRoute
        and changes to these tags will affect them
        """

        def check_this_waypoint(tuple_wp_turn):
            """
            Decides whether or not the waypoint will define the scenario behavior
            """
            if RoadOption.LANEFOLLOW == tuple_wp_turn[1]:
                return False
            elif RoadOption.CHANGELANELEFT == tuple_wp_turn[1]:
                return False
            elif RoadOption.CHANGELANERIGHT == tuple_wp_turn[1]:
                return False
            return True

        # Unused tag for the rest of scenarios,
        # can't be None as they are still valid scenarios
        subtype = 'valid'

        if scenario == 'Scenario4':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.LEFT == tuple_wp_turn[1]:
                        subtype = 'S4left'
                    elif RoadOption.RIGHT == tuple_wp_turn[1]:
                        subtype = 'S4right'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        if scenario == 'Scenario7':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.LEFT == tuple_wp_turn[1]:
                        subtype = 'S7left'
                    elif RoadOption.RIGHT == tuple_wp_turn[1]:
                        subtype = 'S7right'
                    elif RoadOption.STRAIGHT == tuple_wp_turn[1]:
                        subtype = 'S7opposite'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        if scenario == 'Scenario8':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.LEFT == tuple_wp_turn[1]:
                        subtype = 'S8left'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        if scenario == 'Scenario9':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.RIGHT == tuple_wp_turn[1]:
                        subtype = 'S9right'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        return subtype

    @staticmethod
    def scan_route_for_scenarios(route_name, trajectory, world_annotations):
        """
        扫描一条给定的路线，找出所有可能在这条路线上发生的场景。
        Just returns a plain list of possible scenarios that can happen in this route by matching
        the locations from the scenario into the route description
        Args:
            route_name: the town that route belongs to
            trajectory: list of fine grained waypoints location
            world_annotations: every possible scenario trigger point
        Return:  
            A list of scenario definitions with their correspondent parameters
            possible_scenarios: OrderedDict, len(possible_scenarios) is the number of position that is possible to trigger scenarios along this route, 
                                and possible_scenarios[i] is a list of scenarios that is possible to be triggered at the ith position
        """

        # the triggers dictionaries:
        existent_triggers = OrderedDict()
        # We have a table of IDs and trigger positions associated
        possible_scenarios = OrderedDict()

        # Keep track of the trigger ids being added
        latest_trigger_id = 0

        for town_name in world_annotations.keys():
            if town_name != route_name:
                continue

            scenarios = world_annotations[town_name]
            # 遍历每一种场景类型（如 "Scenario4"）。
            for scenario in scenarios:  # For each existent scenario
                scenario_name = scenario["scenario_type"]
                print('load all the {}'.format(scenario_name))
                # 遍历该场景类型下所有可能的事件配置（即不同的触发位置）。
                for event in scenario["available_event_configurations"]:
                    waypoint = event['transform']  # trigger point of this scenario
                    RouteParser.convert_waypoint_float(waypoint)
                    # We match trigger point to the  route, now we need to check if the route affects
                    match_position = RouteParser.match_world_location_to_route(
                        waypoint, trajectory)
                    if match_position is not None:
                        # We match a location for this scenario, create a scenario object so this scenario
                        # can be instantiated later

                        if 'other_actors' in event:
                            other_vehicles = event['other_actors']
                        else:
                            other_vehicles = None
                        scenario_subtype = RouteParser.get_scenario_type(scenario_name, match_position,
                                                                         trajectory)
                        if scenario_subtype is None:
                            continue
                        scenario_description = {
                            'name': scenario_name,
                            'other_actors': other_vehicles,
                            'trigger_position': waypoint,
                            'scenario_type': scenario_subtype, # some scenarios have route dependent configurations
                        }

                        trigger_id = RouteParser.check_trigger_position(waypoint, existent_triggers)
                        if trigger_id is None:
                            # This trigger does not exist create a new reference on existent triggers
                            existent_triggers.update({latest_trigger_id: waypoint})
                            # Update a reference for this trigger on the possible scenarios
                            possible_scenarios.update({latest_trigger_id: []})
                            trigger_id = latest_trigger_id
                            # Increment the latest trigger
                            latest_trigger_id += 1

                        possible_scenarios[trigger_id].append(scenario_description)

        return possible_scenarios, existent_triggers
