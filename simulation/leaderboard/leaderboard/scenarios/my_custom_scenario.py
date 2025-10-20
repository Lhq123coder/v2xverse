# /path/to/your/project/leaderboard/scenarios/my_custom_scenario.py

import math
import random
import json
import carla
import numpy as np

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from leaderboard.scenarios.route_scenario import RouteScenario

from leaderboard.utils.intersect_trace import opendrive_to_carla_transform

class MyCustomScenario(RouteScenario):
    """
    自定义场景类。
    所有自定义逻辑都放在 _initialize_actors 方法中。
    通过 CarlaDataProvider 来获取 world 对象。
    """
    def __init__(self, world, config, traffic_manager,debug_mode=0, ego_vehicles_num=1, log_dir=None, scenario_parameter=None, scenario_v2x_data = None, occlusion_pairs = None):

        self.world = world
        self.traffic_manager = traffic_manager
        self.spawned_actors = []
        # self.scenario_v2x_data = scenario_v2x_data
        self.occlusion_pairs = occlusion_pairs
        super().__init__(world=world, 
                         config=config, 
                         debug_mode=debug_mode,
                         ego_vehicles_num=ego_vehicles_num,
                         log_dir=log_dir,
                         scenario_parameter=scenario_parameter,
                         scenario_v2x_data=scenario_v2x_data)
    
    def _initialize_actors(self, config):
        """
            自定义场景
        """
        print("====== [MyCustomScenario] 正在执行自定义的 V2X场景... ======")
        self.traffic_manager.global_percentage_speed_difference(50.0)
        try:
            
            #scenario_data = self.scenario_v2x_data

            # 获取地图对象，这是使用路点API的关键
            carla_map = self.world.get_map()
            blueprint_library = self.world.get_blueprint_library()
            ego_transform = None
            print(f"开始生成 {len(self.scenario_v2x_data['actor_list'])} 个actor...")
            for actor_info in self.scenario_v2x_data['actor_list']:
                if actor_info['id'] == self.scenario_v2x_data['ego_id']:
                    continue
                actor_id = actor_info['id']
                blueprint_name = actor_info['type_id']
                
                try:
                    blueprint = blueprint_library.find(blueprint_name)
                except IndexError:
                    print(f"警告: 蓝图 '{blueprint_name}' 未找到，已跳过。")
                    continue

                # 设置 role_name 属性以便在模拟器中识别
                if blueprint.has_attribute('role_name'):
                    blueprint.set_attribute('role_name', f'actor_{actor_id}')

                waypoint_data = actor_info['waypoint']
                road_id = waypoint_data['road_id']
                lane_id = waypoint_data['lane_id']
                s = waypoint_data['s']
                
                # 使用地图API直接查找精确的路点
                waypoint = carla_map.get_waypoint_xodr(road_id, lane_id, s)
                
                if waypoint is None:
                    print(f"  - 错误: 无法为 Road ID {road_id}, Lane ID {lane_id} 找到路点。已跳过 actor {actor_id}。")
                    continue
                
                # 从路点获取transform，并稍微增加Z轴高度以放置车轮
                transform = waypoint.transform
                transform.location.z += 0.8 # 从路面向上偏移一小段距离
                
                # 4. 生成 actor
                actor = self.world.try_spawn_actor(blueprint, transform)
                
                if actor:
                    self.spawned_actors.append(actor)
                    print(f"  - 已生成 {actor.type_id} (id: {actor_id}) (映射id: {actor.id})")
                    self.occlusion_pairs.append(actor.id)
                    actor.set_autopilot(True, self.traffic_manager.get_port())
                else:
                    print(f"  - 生成失败: {blueprint_name} at {transform.location}")

            # self.world.tick() # 应用所有生成指令
        except FileNotFoundError:
            print(f"错误: 未在 '{self.json_path}' 路径下找到JSON文件。")
        except Exception as e:
            print(f"发生错误: {e}")
        print("====== [MyCustomScenario] 执行完毕 ======")

    def _clean(self, client):
        if self.world:
            if self.traffic_manager:
                self.traffic_manager.set_synchronous_mode(False)
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)

        if self.spawned_actors:
            print("\n清理生成的 actors...")
            client.apply_batch([carla.command.DestroyActor(actor) for actor in self.spawned_actors])
            print(f"销毁 {len(self.spawned_actors)} 个 actor。")

