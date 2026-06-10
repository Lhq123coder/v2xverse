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
                                                                      AtomicBehavior,
                                                                      BasicAgentBehavior,
                                                                      WaypointFollower,
                                                                      SetInitSpeed,
                                                                      SyncArrival,
                                                                      StopVehicle)
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import InTriggerDistanceToLocation

from srunner.scenarios.basic_scenario import BasicScenario


class HardBrake(AtomicBehavior):
    """
    强制刹停并锁住车辆。

    每 tick 做三件事：
      1) apply_control(throttle=0, brake=1.0, hand_brake=True)
      2) 用 CARLA 原生 actor.get_velocity() 读物理速度
         （不走 CarlaDataProvider 的缓存，避免缓存 0.0 导致误判停止）
      3) 一旦速度 < epsilon，就用 set_target_velocity 把物理速度直接清零，
         并连续保持 hold_ticks 帧后才返回 SUCCESS。

    Args:
        actor: CARLA Actor。
        epsilon: 判定为"已停"的速度阈值 (m/s)。
        hold_ticks: 检测到停止后，再保持刹车这么多帧才 SUCCESS。
                    设大一点（>=20）可避免高速时刹住又被惯性带走的瞬间被误判。
        freeze_after_stop: 停下后是否调用 set_simulate_physics(False) 把车彻底冻住。
                           默认 False；若仍有滑行，开 True。
    """

    def __init__(self, actor, epsilon=0.1, hold_ticks=20,
                 freeze_after_stop=False, name="HardBrake"):
        super(HardBrake, self).__init__(name, actor)
        self._epsilon = epsilon
        self._hold_ticks = hold_ticks
        self._freeze_after_stop = freeze_after_stop
        self._stopped_ticks = 0
        self._frozen = False

    def initialise(self):
        super(HardBrake, self).initialise()
        self._stopped_ticks = 0
        self._frozen = False

    def update(self):
        # 1) 持续下发全力刹车 + 手刹
        self._actor.apply_control(carla.VehicleControl(
            throttle=0.0, brake=1.0, steer=0.0, hand_brake=True))

        # 2) 直接读物理速度（绕过 CarlaDataProvider 缓存）
        vel = self._actor.get_velocity()
        speed = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
        # 调试用，必要时再开
        # print(f"[HardBrake actor={self._actor.id}] speed={speed:.3f} m/s")

        if speed < self._epsilon:
            # 3) 物理速度直接清零，作为终极保险
            try:
                self._actor.set_target_velocity(carla.Vector3D(0, 0, 0))
            except RuntimeError:
                pass
            self._stopped_ticks += 1
            if self._stopped_ticks >= self._hold_ticks:
                if self._freeze_after_stop and not self._frozen:
                    try:
                        self._actor.set_simulate_physics(False)
                        self._frozen = True
                    except RuntimeError:
                        pass
                return py_trees.common.Status.SUCCESS
        else:
            self._stopped_ticks = 0

        return py_trees.common.Status.RUNNING


def _extract_end_location(plan, fallback_transform=None):
    """从 plan 末尾或回退 Transform 取终点 carla.Location。"""
    if fallback_transform is not None and hasattr(fallback_transform, 'location'):
        return fallback_transform.location
    if not plan:
        return None
    last = plan[-1]
    if isinstance(last, tuple):
        return last[0].transform.location
    if isinstance(last, carla.Location):
        return last
    if hasattr(last, 'transform'):
        return last.transform.location
    if hasattr(last, 'location'):
        return last.location
    return None


def drive_to_and_stop(actor, plan, target_speed, end_location,
                      brake_distance=4.0, freeze_after_stop=False,
                      avoid_collision=False, name=None):
    """构造一个 "沿 plan 行驶 → 临近终点提前打断 → 硬刹车" 的子树。

    Args:
        actor: CARLA Actor。
        plan: WaypointFollower 接受的 plan。
        target_speed: 目标速度 (m/s)。
        end_location: carla.Location，作为提前打断 WaypointFollower 的触发点。
        brake_distance: 距 end_location 多远开始刹车（米）。需随 target_speed 调大。
        freeze_after_stop: 停下后是否冻结物理。
        avoid_collision: 是否启用 WaypointFollower 自带的车道阻挡避撞。
    """
    name = name or "drive_to_and_stop_{}".format(actor.id)
    seq = py_trees.composites.Sequence(name)

    follow_or_near = py_trees.composites.Parallel(
        name="{}_follow_or_near".format(name),
        policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
    follow_or_near.add_child(WaypointFollower(
        actor,
        target_speed=target_speed,
        plan=plan,
        blackboard_queue_name=None,
        avoid_collision=avoid_collision,
        name="{}_follow".format(name)))
    if end_location is not None:
        follow_or_near.add_child(InTriggerDistanceToLocation(
            actor, end_location, brake_distance,
            name="{}_near_end".format(name)))

    seq.add_child(follow_or_near)
    seq.add_child(HardBrake(
        actor,
        freeze_after_stop=freeze_after_stop,
        name="{}_brake".format(name)))
    return seq
# from agents.navigation.behavior_types import Cautious, Normal, Aggressive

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
class JunLeftStraight(BasicScenario):
    """
    JunctionSame 场景类。
    所有自定义逻辑都放在 _initialize_actors 方法中。
    通过 CarlaDataProvider 来获取 world 对象。
    """
    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, scenario_v2x_data = None, timeout=30):

        # behavior_options = [Cautious, Normal, Aggressive]
        # self.occludee_driveType = random.choice(behavior_options)()

        self.world = world
        # self.spawned_actors = []
        self.scenario_v2x_data = scenario_v2x_data
        self.occluder = None
        self.occludee = None
       
        ocr_id = scenario_v2x_data['occluder_id']
        self.occluder_speed = scenario_v2x_data['actor_list'][ocr_id]['speed']

        oce_id = scenario_v2x_data['occludee_id']
        self.occludee_speed = scenario_v2x_data['actor_list'][oce_id]['speed']

        # self.npc_list = scenario_v2x_data['npc_list']
        self.timeout = timeout

        super(JunLeftStraight, self).__init__("JunLeftStraight",
                                            ego_vehicles,
                                            config,
                                            world,
                                            debug_mode,
                                            criteria_enable=criteria_enable)
    
    def _initialize_actors(self, config):
        """
            自定义场景
        """
        print("====== 正在生成 JunLeftStraight 场景 ======")
        self.npc_list = []
        self.npc_list_endPoint = []
        self.scenario_v2x_data['vehcile_id'] = {}
        # self.world.debug.draw_point(self.scenario_v2x_data['occluder_trace'][-1] + carla.Location(z=1), 
        #                             size=0.2, color=carla.Color(0, 255, 255), life_time=100000)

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
        # 仿照 straight_ped_crosslane.py，给 ego 一个初始速度避免起步延迟
        ego = self.ego_vehicles[0]
        ego_transform = ego.get_transform()
        ego_yaw = ego_transform.rotation.yaw * (math.pi / 180)
        vx = math.cos(ego_yaw) * 7.0
        vy = math.sin(ego_yaw) * 7.0
        ego.set_target_velocity(carla.Vector3D(vx, vy, 0))

        print("====== JunLeftStraight 场景生成完毕 ======")
    
    def _create_behavior(self):
        """
        构建场景行为树：occluder / occludee / 每辆 NPC 都按
        "沿 trace 行驶 → 临近终点提前打断 → 硬刹车停止" 的统一模式执行。
        所有子序列并行运行，root 等全部 SUCCESS 后结束。
        """
        print(f"occludee 当前速度: {self.occludee_speed}")

        # ---- 终点 location（优先取显式 transform_end，否则回退到 trace 末尾） ----
        occluder_end = _extract_end_location(
            self.scenario_v2x_data.get('occluder_trace'),
            fallback_transform=self.scenario_v2x_data.get('occluder_transform_end'))
        occludee_end = _extract_end_location(
            self.scenario_v2x_data.get('occludee_trace'),
            fallback_transform=self.scenario_v2x_data.get('occludee_transform_end'))

        # ---- 刹车提前距离：按速度自适应（v^2 / (2a) + 安全余量） ----
        def _brake_dist(speed_mps, decel=5.0, margin=2.0):
            return max(3.0, speed_mps * speed_mps / (2.0 * decel) + margin)

        # ---- 二阶段触发位置：等 ego 到达 trigger_position_two 后其他车才动 ----
        trigger_two = self.scenario_v2x_data.get('trigger_position_two')
        trigger_loc = trigger_two.location if trigger_two is not None else None
        trigger_radius = 3.0  # ego 进入半径内即触发

        if trigger_loc is not None:
            print(f"actor 运动触发点 trigger_position_two: {trigger_loc} (半径 {trigger_radius} m)")
        else:
            print("警告: scenario_v2x_data 中没有 trigger_position_two，actors 将立即出发")

        def _wait_for_ego():
            """py_trees 节点不可复用，每个 sequence 各 new 一个独立的触发节点。"""
            if trigger_loc is None:
                return None
            return InTriggerDistanceToLocation(
                self.ego_vehicles[0], trigger_loc, trigger_radius,
                name="wait_ego_at_trigger_two")

        root = py_trees.composites.Parallel(
            name="JunLeftStraight",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)

        # ---------------- ego ----------------
        # ego 由 leaderboard 的 autonomous_agent 控制。
        # 在 _initialize_actors 中已设置初速度 (7 m/s) 避免起步延迟。

        def _build_actor_sequence(name, actor, plan, speed, end_location,
                                   brake_at_end=False, freeze_after_stop=False,
                                   avoid_collision=False):
            """构造 '等 ego 到 trigger_position_two → 设初速度 → 行驶' 的子树。

            brake_at_end=True 时在终点附近会硬刹停（用于 occluder 这种需要"路障"的车）；
            否则只跑完 WaypointFollower 自然结束，不主动刹车。
            """
            seq = py_trees.composites.Sequence(name)
            wait_node = _wait_for_ego()
            if wait_node is not None:
                seq.add_child(wait_node)
            seq.add_child(SetInitSpeed(actor, speed))
            if brake_at_end:
                seq.add_child(drive_to_and_stop(
                    actor=actor,
                    plan=plan,
                    target_speed=speed,
                    end_location=end_location,
                    brake_distance=_brake_dist(speed),
                    freeze_after_stop=freeze_after_stop,
                    avoid_collision=avoid_collision,
                    name=name))
            else:
                # 不刹车版本：跑完 plan 即自然 SUCCESS
                seq.add_child(WaypointFollower(
                    actor,
                    target_speed=speed,
                    plan=plan,
                    blackboard_queue_name=None,
                    avoid_collision=avoid_collision,
                    name="{}_follow".format(name)))
            return seq

        # ---------------- occluder ----------------
        root.add_child(_build_actor_sequence(
            name="occluder_sequence",
            actor=self.occluder,
            plan=self.scenario_v2x_data['occluder_trace'],
            speed=self.occluder_speed,
            end_location=occluder_end,
            brake_at_end=True,           # 仅 occluder 在终点硬刹停
            freeze_after_stop=True))     # 遮挡车作"路障"，停后冻住最稳

        # ---------------- occludee ----------------
        root.add_child(_build_actor_sequence(
            name="occludee_sequence",
            actor=self.occludee,
            plan=self.scenario_v2x_data['occludee_trace'],
            speed=self.occludee_speed,
            end_location=occludee_end))   # 不刹车，跑完 plan 即可

        # ---------------- NPCs ----------------
        for npc_data in self.npc_list:
            npc_actor = npc_data['actor']
            npc_speed = npc_data['speed']
            npc_trace = npc_data['trace']
            npc_end_loc = _extract_end_location(
                npc_trace, fallback_transform=npc_data.get('end_point'))
            root.add_child(_build_actor_sequence(
                name=f"npc_{npc_actor.id}_sequence",
                actor=npc_actor,
                plan=npc_trace,
                speed=npc_speed,
                end_location=npc_end_loc,
                avoid_collision=True))    # NPC 不刹车，但开启避撞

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
