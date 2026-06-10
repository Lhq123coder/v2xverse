# /path/to/your/project/leaderboard/scenarios/my_custom_scenario.py

import math
import random
import json
import operator
import carla
import py_trees
import numpy as np

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import Idle
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorTransformSetter,
                                                                      BasicAgentBehavior,
                                                                      WaypointFollower,
                                                                      SetInitSpeed,
                                                                      LaneChange,
                                                                      StopVehicle)
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import InTriggerDistanceToVehicle, InTriggerDistanceToLocation
from srunner.scenariomanager.scenarioatomics.my_trigger_condition import InTriggerToMoveOccPos
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest

from srunner.scenarios.basic_scenario import BasicScenario
from agents.navigation.behavior_types import Cautious, Normal, Aggressive

# from leaderboard.utils.intersect_trace import (get_route, 
#                                                get_waypoint_before_distance, 
#                                                predict_time_with_kinematics)
# from leaderboard.utils.intersect_trace import opendrive_to_carla_transform

# def get_transform(position_info):
#     x, y, z = position_info['coord']
#     wp_position = opendrive_to_carla_transform(
#         x, y, z, position_info['heading']
#     )
#     return wp_position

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
class JunRamp(BasicScenario):
    """
    JunctionSame 场景类。
    所有自定义逻辑都放在 _initialize_actors 方法中。
    通过 CarlaDataProvider 来获取 world 对象。
    """
    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, scenario_v2x_data = None, timeout=30):

        behavior_options = [Cautious, Normal, Aggressive]
        self.occludee_driveType = random.choice(behavior_options)()

        self.world = world
        # self.spawned_actors = []

        self.scenario_v2x_data = scenario_v2x_data
        self.occluder = None
        self.occludee = None
       
        ocr_id = scenario_v2x_data['occluder_id']
        self.occluder_speed = scenario_v2x_data['actor_list'][ocr_id]['speed']
        self.occluder_action = scenario_v2x_data['actor_list'][ocr_id]['action']
        print(self.occluder_action)

        oce_id = scenario_v2x_data['occludee_id']
        self.occludee_speed = scenario_v2x_data['actor_list'][oce_id]['speed']

        # self.npc_list = scenario_v2x_data['npc_list']
        self.timeout = timeout

        super(JunRamp, self).__init__("JunRamp",
                                            ego_vehicles,
                                            config,
                                            world,
                                            debug_mode,
                                            criteria_enable=criteria_enable)
    
    def _initialize_actors(self, config):
        """
            自定义场景
        """
        print("====== 正在生成 JunRamp 场景 ======")
        self.npc_list = []
        self.npc_list_endPoint = []
        self.scenario_v2x_data['vehcile_id'] = {}


        if self.scenario_v2x_data['occluder_transform']:
            self.occluder = CarlaDataProvider.request_new_actor(self.scenario_v2x_data['occluder_blueprint_name'], self.scenario_v2x_data['occluder_transform'])
            self.occluder.set_simulate_physics(enabled=True)
            self.other_actors.append(self.occluder)
            if self.occluder:
                self.scenario_v2x_data['vehcile_id'][1] = self.occluder.id
                # print(f"  - 已生成 {self.occluder.type_id}  (内置id: {self.occluder.id})")
                # self.occlusion_pairs.append(self.occluder.id)
            else:
                print(f"  --- occluder 生成失败 ----")

        self.occludee = CarlaDataProvider.request_new_actor(self.scenario_v2x_data['occludee_blueprint_name'], self.scenario_v2x_data['occludee_transform'])
        self.occludee.set_simulate_physics(enabled=True)
        self.other_actors.append(self.occludee)
        if self.occludee:
            self.scenario_v2x_data['vehcile_id'][2] = self.occludee.id
            # print(f"  - 已生成 {self.occludee.type_id}  (内置id: {self.occludee.id})")
            # self.occlusion_pairs.append(self.occludee.id)
        else:
            print(f"  --- occludee 生成失败 ----")

        
        id = 2
        for speed, type_id, actor_wp, actor_wp_end, actor_trace in self.scenario_v2x_data['npc_transform_list']:
            npc = CarlaDataProvider.request_new_actor(type_id, actor_wp)
            npc.set_simulate_physics(enabled=True)
            self.other_actors.append(npc)
            if npc:
                id += 1
                # print(f"  - 已生成 {npc.type_id}  (内置id: {npc.id})")
                self.scenario_v2x_data['vehcile_id'][id] = npc.id
                # npc_list.append(npc.id)
                # npc.set_autopilot(True)
                # self.npc_actors.append(npc)  # 保存 NPC 实体对象
                # 将 actor 实体、速度和轨迹作为一个字典保存下来
                self.npc_list.append({
                    'actor': npc,
                    'speed': speed,
                    'trace': actor_trace,
                    'end_point': actor_wp_end
                })
                # self.npc_list_endPoint.append(actor_wp_end)
            else:
                print(f"  --- npc{id} 生成失败 ----")

        # occludee_time = predict_time_with_kinematics(self.scenario_v2x_data['ego_trace'],  (self.ego_vehicles[0].get_speed_limit() - Cautious.speed_lim_dist) / 3.6)
        # print(f"ego 到冲突点的时间 :{occludee_time}")
        # print(f"occludee放置 :{round(occludee_time * self.occludee_speed, 0)}")
        # occludee_new_point = get_waypoint_before_distance(self.scenario_v2x_data['conflict_point'], round(occludee_time * self.occludee_speed, 0))
        # CarlaDataProvider.get_world().debug.draw_point(occludee_new_point.transform.location + carla.Location(z=1), size=0.1, color=carla.Color(r=0, g=0, b=255), life_time=5000.0)
        # self.occludee.set_transform(occludee_new_point.transform)
        # self.world.tick() # 应用所有生成指令

        # 在 _initialize_actors 中立即设置 ego 初速度，确保 ego 一开始就在移动
        ego = self.ego_vehicles[0]
        ego_transform = ego.get_transform()
        ego_yaw = ego_transform.rotation.yaw * (math.pi / 180)
        vx = math.cos(ego_yaw) * 5.0
        vy = math.sin(ego_yaw) * 5.0
        ego.set_target_velocity(carla.Vector3D(vx, vy, 0))

        print("====== JunRamp 场景生成完毕 ======")
    
    def _create_behavior(self):
        """
        Basic behavior do nothing, i.e. Idle
        """
        # InTriggerDistanceToLocationAlongRoute：计算沿路线的距离，考虑道路网络

        print(f"occludee 当前速度: {self.occludee_speed}")
        # load_speed_max = (self.occluder.get_speed_limit() - Cautious.speed_lim_dist) / 3.6
        load_speed_max = 8
        # start_speed = (self.occluder.get_speed_limit() - 20) / 3.6

        # start_speed = 10 / 3.6
        # print(f"start_speed 速度: {start_speed}")
        # print(f"occluder 巡航速度: {load_speed_max}")
        

        # occludee 定义立即设置初始速度的行为
        set_init_speed_occludee = SetInitSpeed(
            self.occludee,
            self.occludee_speed)
        # occluder 定义立即设置初始速度的行为
        set_init_speed_occluder = SetInitSpeed(
            self.occluder,
            self.occluder_speed)

        # 行为: 让被遮挡车辆沿着预定轨迹行驶
        move_occludee_actor = WaypointFollower(
            self.occludee,
            target_speed = self.occludee_speed,
            plan=self.scenario_v2x_data['occludee_trace'],
            blackboard_queue_name=None,
            avoid_collision=False)
        
        # move_occluder_actor = WaypointFollower(
        #     self.occluder,
        #     target_speed = self.occluder_speed,
        #     plan=self.scenario_v2x_data['occluder_trace'],
        #     blackboard_queue_name=None,
        #     avoid_collision=False)
        direction = self.occluder_action.split('_')[0]
        # 定义变道行为
        move_occluder_actor = LaneChange(
            self.occluder,
            speed=self.occluder_speed,
            direction=direction,
            distance_same_lane=0.5,      # 开局直行 0.1 米（相当于立刻开始变道）
            distance_lane_change=3.0,   # 用 3 米的纵向距离来完成平滑变道
            distance_other_lane=50.0    # 变道完成后，在新车道上继续直行 100 米
        )
        
        root = py_trees.composites.Parallel(
            name="JunRamp",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        occluder_sequence = py_trees.composites.Sequence("occluder_sequence")
        occludee_sequence = py_trees.composites.Sequence("occludee_sequence")
        # ego_sequence = py_trees.composites.Sequence("ego_sequence")
        

        # 将并行节点添加到主序列中
        occluder_sequence.add_child(set_init_speed_occluder)
        occluder_sequence.add_child(move_occluder_actor)

        # ego_sequence.add_child(set_init_speed_ego)
        # ego_sequence.add_child(Idle())
        
        # occludee_sequence.add_child(wait_for_ego_trigger_point)
        occludee_sequence.add_child(set_init_speed_occludee)
        occludee_sequence.add_child(move_occludee_actor)
        # '''
        # ================== 新增：加载自定义 NPC 行为 ==================
        for npc_data in self.npc_list:
            npc_actor = npc_data['actor']
            npc_speed = npc_data['speed']
            npc_trace = npc_data['trace']
            npc_endPo = npc_data['end_point']
            
            npc_seq = py_trees.composites.Sequence(f"npc_{npc_actor.id}_sequence")
            
            # 1. 设置 NPC 的初始速度
            npc_seq.add_child(SetInitSpeed(npc_actor, npc_speed))
            
            # 2. 使用 WaypointFollower 让 NPC 沿着特定的 Trace 行驶
            npc_seq.add_child(WaypointFollower(
                npc_actor,
                target_speed=npc_speed,
                plan=npc_trace,
                blackboard_queue_name=None,
                avoid_collision=True  # 建议开启防碰撞避免 NPC 互相穿模，除非有特殊需求
            ))
            # 2. 启用 BasicAgentBehavior 进行自动驾驶并避障
            # npc_seq.add_child(BasicAgentBehavior(
            #     npc_actor,
            #     target_location=npc_endPo.location,
            #     # opt_dict={'ignore_traffic_lights': False, 'ignore_stop_signs': False} # 可选：确保遵守交规
            # ))
            # 3. 轨迹走完后，踩满刹车停车 (brake=1.0)
            npc_seq.add_child(StopVehicle(npc_actor, 5.0))
            
            # 将该 NPC 的序列添加到并行的 root 节点中
            root.add_child(npc_seq)
        # ===============================================================
        # '''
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
