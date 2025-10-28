# /path/to/your/project/leaderboard/scenarios/my_custom_scenario.py

import math
import random
import json
import carla
import py_trees
import numpy as np

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import Idle
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorTransformSetter,
                                                                      BasicAgentBehavior,
                                                                      WaypointFollower,
                                                                      SetInitSpeed,
                                                                      SyncArrival)
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import InTriggerDistanceToVehicle, InTriggerDistanceToLocation
from srunner.scenariomanager.scenarioatomics.my_trigger_condition import InTriggerToMoveOccPos
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest

from srunner.scenarios.basic_scenario import BasicScenario
from agents.navigation.behavior_types import Cautious, Normal, Aggressive

from leaderboard.utils.intersect_trace import (get_route, 
                                               get_waypoint_before_distance, 
                                               predict_time_with_kinematics)
from leaderboard.utils.intersect_trace import opendrive_to_carla_transform


class JunctionSame(BasicScenario):
    """
    JunctionSame 场景类。
    所有自定义逻辑都放在 _initialize_actors 方法中。
    通过 CarlaDataProvider 来获取 world 对象。
    """
    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, scenario_v2x_data = None, occlusion_pairs = None,
                timeout=30):

        behavior_options = [Cautious, Normal, Aggressive]
        self.occludee_driveType = random.choice(behavior_options)()

        self.world = world
        # self.spawned_actors = []

        self.scenario_v2x_data = scenario_v2x_data
        self.occlusion_pairs = occlusion_pairs
        self.occluder = None
        self.occludee = None
        self.occluder_speed = 24 / 3.6 # Cautious
        self.occludee_speed = 40 / 3.6

        self.timeout = timeout

        super(JunctionSame, self).__init__("JunctionSame",
                                            ego_vehicles,
                                            config,
                                            world,
                                            debug_mode,
                                            criteria_enable=criteria_enable)

    '''
    def _initialize_actors(self, config):
        """
            自定义场景
        """
        print("====== 正在生成 JunctionSame 场景 ======")
        try:
            
            #scenario_data = self.scenario_v2x_data

            # 获取地图对象，这是使用路点API的关键
            carla_map = self.world.get_map()
            blueprint_library = self.world.get_blueprint_library()
            print(f"开始生成 {len(self.scenario_v2x_data['actor_list'])} 个actor...")
            for actor_info in self.scenario_v2x_data['actor_list']:
                actor = None
                actor_id = actor_info['id']
                blueprint_name = actor_info['type_id']
                waypoint_data = actor_info['waypoint']
                road_id = waypoint_data['road_id']
                lane_id = waypoint_data['lane_id']
                s = waypoint_data['s']
                # 使用地图API直接查找精确的路点
                waypoint = carla_map.get_waypoint_xodr(road_id, lane_id, s)
                if waypoint is None:
                    print(f"  - 错误: 无法为 Road ID {road_id}, Lane ID {lane_id} 找到路点。已跳过 actor {actor_id}。")
                    continue
                
                if actor_id == self.scenario_v2x_data['ego_id']:
                    self.start_waypoint = waypoint
                    continue
                # 暂时去掉其他npc
                if actor_id != self.scenario_v2x_data['occlusion_pairs'][0][1] and actor_id != self.scenario_v2x_data['occlusion_pairs'][0][0]:
                    continue
                
                try:
                    blueprint = blueprint_library.find(blueprint_name)
                except IndexError:
                    print(f"警告: 蓝图 '{blueprint_name}' 未找到，已跳过。")
                    continue

                # 设置 role_name 属性以便在模拟器中识别
                if blueprint.has_attribute('role_name'):
                    blueprint.set_attribute('role_name', f'actor_{actor_id}')

                
                # 从路点获取transform，并稍微增加Z轴高度以放置车轮
                transform = waypoint.transform
                transform.location.z += 0.8 # 从路面向上偏移一小段距离

                # 4. 生成 actor
                # actor = self.world.try_spawn_actor(blueprint, transform)
                actor = CarlaDataProvider.request_new_actor(blueprint_name, transform)
                actor.set_simulate_physics(enabled=True)
                if actor_id == self.scenario_v2x_data['occlusion_pairs'][0][1]:
                    self.occludee = actor
                    # self.occludee.set_simulate_physics(True)

                elif actor_id == self.scenario_v2x_data['occlusion_pairs'][0][0]:
                    self.occluder = actor
                
                if actor:
                    self.other_actors.append(actor)
                    print(f"  - 已生成 {actor.type_id} (id: {actor_id}) (映射id: {actor.id})")
                    self.occlusion_pairs.append(actor.id)
                else:
                    print(f"  - 生成失败: {blueprint_name} at {transform.location}")

            # self.world.tick() # 应用所有生成指令
        except FileNotFoundError:
            print(f"错误: 未在 '{self.json_path}' 路径下找到JSON文件。")
        except Exception as e:
            print(f"发生错误: {e}")
        print("====== JunctionSame 场景生成完毕 ======")
    '''

    def _initialize_actors(self, config):
        """
            自定义场景
        """
        print("====== 正在生成 JunctionSame 场景 ======")

        if self.scenario_v2x_data['occluder_transform']:
            self.occluder = CarlaDataProvider.request_new_actor(self.scenario_v2x_data['occluder_blueprint_name'], self.scenario_v2x_data['occluder_transform'])
            self.occluder.set_simulate_physics(enabled=True)
            self.other_actors.append(self.occluder)
            if self.occluder:
                print(f"  - 已生成 {self.occluder.type_id}  (内置id: {self.occluder.id})")
                self.occlusion_pairs.append(self.occluder.id)
            else:
                print(f"  --- occluder 生成失败 ----")

        self.occludee = CarlaDataProvider.request_new_actor(self.scenario_v2x_data['occludee_blueprint_name'], self.scenario_v2x_data['occludee_transform'])
        self.occludee.set_simulate_physics(enabled=True)
        self.other_actors.append(self.occludee)
        if self.occludee:
            print(f"  - 已生成 {self.occludee.type_id}  (内置id: {self.occludee.id})")
            self.occlusion_pairs.append(self.occludee.id)
        else:
            print(f"  --- occludee 生成失败 ----")

        self.occludee_speed = (self.occludee.get_speed_limit() + random.choice([-10, 0, 10])) / 3.6

        occludee_time = predict_time_with_kinematics(self.scenario_v2x_data['ego_trace'],  (self.ego_vehicles[0].get_speed_limit() - Cautious.speed_lim_dist) / 3.6)
        print(f"ego 到冲突点的时间 :{occludee_time}")
        print(f"occludee放置 :{round(occludee_time * self.occludee_speed, 0)}")
        occludee_new_point = get_waypoint_before_distance(self.scenario_v2x_data['conflict_point'], round(occludee_time * self.occludee_speed, 0))
        CarlaDataProvider.get_world().debug.draw_point(occludee_new_point.transform.location + carla.Location(z=1), size=0.1, color=carla.Color(r=0, g=0, b=255), life_time=5000.0)
        self.occludee.set_transform(occludee_new_point.transform)
        # self.world.tick() # 应用所有生成指令

        print("====== JunctionSame 场景生成完毕 ======")
    
    def _create_behavior(self):
        """
        Basic behavior do nothing, i.e. Idle
        """
        # InTriggerDistanceToLocationAlongRoute：计算沿路线的距离，考虑道路网络

        #### 冲突场景触发
        # wait_for_ego_trigger_point = InTriggerDistanceToLocation(
        #     self.ego_vehicles[0], # (carla.Actor) 你要监视的 Actor
        #     self.scenario_v2x_data['conflict_trigger_position'].location, # (carla.Location) 你的目标点
        #     2, #(float) 触发半径（米）
        #     name="Conflict_Scene_Trigger" # (str, 可选) 行为树节点的名称
        # )
        
        # 更新 occludee 速度
       
        print(f"occludee 当前速度: {self.occludee_speed}")
        load_speed_max = (self.occluder.get_speed_limit() - Cautious.speed_lim_dist) / 3.6
        # start_speed = (self.occluder.get_speed_limit() - 20) / 3.6
        start_speed = 10 / 3.6
        print(f"start_speed 速度: {start_speed}")
        print(f"occluder 巡航速度: {load_speed_max}")
        
        
        ##### new 冲突场景触发
        # wait_for_ego_trigger_point = InTriggerToMoveOccPos(
        #     self.ego_vehicles[0], # (carla.Actor) 你要监视的 Actor
        #     self.occludee,
        #     self.occludee_speed,
        #     self.scenario_v2x_data['ego_trace'],
        #     self.scenario_v2x_data['conflict_trigger_position'].location, # (carla.Location) 你的目标点
        #     2, #(float) 触发半径（米）
        #     name="Conflict_Scene_Trigger" # (str, 可选) 行为树节点的名称
        # )

        # occludee 定义立即设置初始速度的行为
        set_init_speed_occludee = SetInitSpeed(
            self.occludee,
            self.occludee_speed)
        # occluder 定义立即设置初始速度的行为
        set_init_speed_occluder = SetInitSpeed(
            self.occluder,
            start_speed)
        # ego 定义立即设置初始速度的行为
        set_init_speed_ego = SetInitSpeed(
            self.ego_vehicles[0],
            start_speed)

        # 行为: 让被遮挡车辆沿着预定轨迹行驶
        move_occludee_actor = WaypointFollower(
            self.occludee,
            target_speed = self.occludee_speed,
            plan=self.scenario_v2x_data['occludee_trace'],
            blackboard_queue_name=None,
            avoid_collision=False)
        
        move_occluder_actor = WaypointFollower(
            self.occluder,
            target_speed = load_speed_max,
            plan=self.scenario_v2x_data['occluder_trace'],
            blackboard_queue_name=None,
            avoid_collision=False)
        
        root = py_trees.composites.Parallel(
            name="JunctionSame",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        occluder_sequence = py_trees.composites.Sequence("occluder_sequence")
        occludee_sequence = py_trees.composites.Sequence("occludee_sequence")
        # ego_sequence = py_trees.composites.Sequence("ego_sequence")
        

        # 将并行节点添加到主序列中
        
        occluder_sequence.add_child(set_init_speed_occluder)
        occluder_sequence.add_child(set_init_speed_ego)
        occluder_sequence.add_child(move_occluder_actor)

        # ego_sequence.add_child(set_init_speed_ego)
        # ego_sequence.add_child(Idle())
        
        # occludee_sequence.add_child(wait_for_ego_trigger_point)
        occludee_sequence.add_child(set_init_speed_occludee)
        occludee_sequence.add_child(move_occludee_actor)

        # root.add_child(ego_sequence)
        root.add_child(occluder_sequence)
        root.add_child(occludee_sequence)
        # 添加一个空闲行为，以防上述行为提前结束
        # sequence.add_child(Idle())
        return root
    # '''

    def _create_test_criteria(self):
        """
        A list of all test criteria will be created that is later used
        in parallel behavior tree.
        """
        criteria = []

        collison_criteria = CollisionTest(self.ego_vehicles[0])
        criteria.append(collison_criteria)

        return criteria

    def __del__(self):
        """
        Remove all actors upon deletion
        """
        self.remove_all_actors() 
