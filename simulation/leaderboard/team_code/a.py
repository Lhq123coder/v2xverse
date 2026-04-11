import imp
import time
import torch
import math
import cv2
import carla
import numpy as np
from PIL import Image
import pdb
import sys
import yaml
import os

from typing import OrderedDict

from codriving.utils.torch_helper import \
        move_dict_data_to_device, build_dataloader
from common.torch_helper import load_checkpoint as load_planning_model_checkpoint

from team_code.utils.carla_birdeye_view import BirdViewProducer, BirdViewCropType, PixelDimensions
from team_code.pnp_infer_action_e2e import PnP_infer

from team_code.planner_pnp import RoutePlanner
import team_code.utils.yaml_utils as yaml_utils
import re
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from leaderboard.sensors.fixed_sensors import draw_rsu_location_debug
from leaderboard.sensors.fixed_sensors import RoadSideUnit, get_rsu_point
from leaderboard.sensors.fixed_sensors import get_rsu_point2, get_vehicle_point,get_rsu_point3,getNoPoint
from leaderboard.sensors.fixed_sensors import get_two_diagonal_traffic_lights,get_rsu_positions_from_four_lights
from leaderboard.autoagents import autonomous_agent

from opencood.tools import train_utils, inference_utils
from opencood.tools.train_utils import create_model as create_perception_model
from opencood.tools.train_utils import load_saved_model as load_perception_model
from opencood.data_utils.datasets import build_dataset

from common.registry import build_object_within_registry_from_config as build_planning_model
from common.io import load_config_from_yaml

from codriving import CODRIVING_REGISTRY
from codriving.models.model_decoration import decorate_model
from leaderboard.utils.intersect_trace import occlusion_pairs,getwayPointById
 
def get_entry_point():
    return "PnP_Agent"

def get_camera_intrinsic(sensor):
    """
    Retrieve the camera intrinsic matrix.
    Parameters
    ----------
    sensor : carla.sensor
        Carla rgb camera object.
    Returns
    -------
    matrix_x : list
        The 2d intrinsic matrix.
    """
    VIEW_WIDTH = int(sensor['width'])
    VIEW_HEIGHT = int(sensor['height'])
    VIEW_FOV = int(float(sensor['fov']))
    # VIEW_WIDTH = int(sensor.attributes['image_size_x'])
    # VIEW_HEIGHT = int(sensor.attributes['image_size_y'])
    # VIEW_FOV = int(float(sensor.attributes['fov']))

    matrix_k = np.identity(3)
    matrix_k[0, 2] = VIEW_WIDTH / 2.0
    matrix_k[1, 2] = VIEW_HEIGHT / 2.0
    matrix_k[0, 0] = matrix_k[1, 1] = VIEW_WIDTH / \
        (2.0 * np.tan(VIEW_FOV * np.pi / 360.0))

    return matrix_k.tolist()

def get_camera_extrinsic(cur_extrin, ref_extrin):
    """
    Args:
        cur_extrin (carla.Transform): current extrinsic
        ref_extrin (carla.Transform): reference extrinsic
    Returns:
        extrin (list): 4x4 extrinsic matrix with respect to reference coordinate system 
    """
    extrin = np.array(ref_extrin.get_inverse_matrix()) @ np.array(cur_extrin.get_matrix())
    return extrin.tolist()


#### agents
class PnP_Agent(autonomous_agent.AutonomousAgent):
    """
    Navigated by a pipline with perception then prediction, from sensor data to control signal
    """
    def __init__(self, path_to_conf_file,ego_vehicles_num=1, scenario_v2x_data = None):
        self.occlusion_pairs=[]
        self.id_dic={}
        self.scenario_v2x_data=scenario_v2x_data
            # =getwayPointById(scenario_v2x_data,1)
        super().__init__(path_to_conf_file=path_to_conf_file, 
                        ego_vehicles_num=ego_vehicles_num)
    def setup(self, path_to_conf_file, ego_vehicles_num):
        # print(self.occlusion_pairs)
        self.agent_name = "pnp"
        self.wall_start = time.time()
        self.initialized = False
        self._rgb_sensor_data = {"width": 800, "height": 600, "fov": 100}
        self._sensor_data = self._rgb_sensor_data.copy()
        self.ego_vehicles_num = ego_vehicles_num   

        # load agent config
        self.config = yaml.load(open(path_to_conf_file),Loader=yaml.Loader)
        self.use_semantic = self.config['perception'].get('use_semantic', False)
        print('if use semantic?', self.use_semantic)
        
        # load perception model and dataloader
        perception_hypes = yaml_utils.load_yaml(self.config['perception']['perception_model_dir'])
        #print(perception_hypes)
        self.config['perception']['perception_hypes'] = perception_hypes
        # self.config.perception_hypes = perception_hypes
        #CL
        '''
        routes_path = os.environ.get("ROUTES", "")
        match = re.search(r"_r(\d+)", routes_path)
        route_id = int(match.group(1))# 7
        comm_latency = (1664524  * route_id + 1013904223) % (2**32)
        comm_latency = (comm_latency % 3 + 3) * 4
        self.config['simulation'].update({"comm_latency": comm_latency})
        print(f"###### 当前延迟: {comm_latency * 50}ms")
        '''
        # pose noise
        # np.random.seed(30330)
        # torch.manual_seed(10000)
        # 开启 姿态误差 测试 0.2-0.6
        # pose_error = {'pos_std': 0.6,
        #               'rot_std': 2,#0.6
        #               'pos_mean': 2,#0.2
        #               'rot_mean': 0.2
        #               }
        # self.config['perception'].update({"pose_error": pose_error})
        if 'pose_error' in self.config['perception']:
            noise_setting = OrderedDict()
            noise_args = {'pos_std': self.config['perception']['pose_error']['pos_std'],
                            'rot_std': self.config['perception']['pose_error']['rot_std'],
                            'pos_mean': self.config['perception']['pose_error']['pos_mean'],
                            'rot_mean': self.config['perception']['pose_error']['rot_mean']}

            noise_setting['add_noise'] = True
            noise_setting['args'] = noise_args

            if self.config['perception']['pose_error'].get('use_laplace',False):
                noise_setting['args']['laplace'] = True

            print(f"Noise Added: {noise_args['pos_std']}/{noise_args['rot_std']}/{noise_args['pos_mean']}/{noise_args['rot_mean']}.")
            perception_hypes.update({"noise_setting": noise_setting})

        perception_dataloader = build_dataset(perception_hypes, visualize=True, train=False)
        print('Creating perception Model')
        self.perception_model = create_perception_model(perception_hypes)
        print('Loading perception Model from checkpoint')
        resume_epoch, self.perception_model = load_perception_model(self.config['perception']['perception_model_dir'], self.perception_model)
        print(f"resume from {resume_epoch} epoch.")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.perception_model.to(device)
        self.perception_model.eval()

        # load planning model
        planner_config = load_config_from_yaml(self.config['planning']['planner_config'])
        planning_model_config = planner_config['model'] #
        print('Creating planning Model')
        planning_model = build_planning_model(
            CODRIVING_REGISTRY,
            planning_model_config,
        )
        print('Loading planning Model from checkpoint')
        load_planning_model_checkpoint(self.config['planning']['planner_model_checkpoint'], device, planning_model)
        model_decoration_config = planner_config['model_decoration']
        decorate_model(planning_model, **model_decoration_config)
        planning_model.to(device)
        planning_model.eval()
        self.planning_model = planning_model

        # core module, infer the action from sensor data
        if self.config['planning']['core_method'] == 'MotionNet':
            self.infer = PnP_infer(config=self.config,
                                ego_vehicles_num=self.ego_vehicles_num,
                                perception_model=self.perception_model,
                                planning_model=planning_model,
                                perception_dataloader=perception_dataloader,
                                device=device)


    def _init(self):
        """
        initialization before the first step of simulation
        """
        self._route_planner = RoutePlanner(2.0, 10.0)
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True
        self.first_generate_rsu = True
        self.first_generate_cav=True
        self.vehicle_num = 0
        self.step = -1

        print('Set BEV producers')
        self.birdview_producer = BirdViewProducer(
            CarlaDataProvider.get_client(),  # carla.Client
            target_size=PixelDimensions(width=400, height=400),
            pixels_per_meter=5,
            crop_type=BirdViewCropType.FRONT_AND_REAR_AREA,
        )

    def _get_position(self, tick_data):
        # GPS coordinate!
        gps = tick_data["gps"]
        gps = (gps - self._route_planner.mean) * self._route_planner.scale
        return gps
    
    def get_save_path(self):
        return  self.infer.save_path   
    
    def pose_def(self):
        """
        location of sensor related to vehicle
        """
        self.lidar_pose = carla.Transform(carla.Location(x=1.3,y=0.0,z=1.85),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=-90.0))
        self.camera_front_pose = carla.Transform(carla.Location(x=1.3,y=0.0,z=2.3),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=0.0))
        self.camera_rear_pose = carla.Transform(carla.Location(x=-1.3,y=0.0,z=2.3),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=180.0))
        self.camera_left_pose = carla.Transform(carla.Location(x=1.3,y=0.0,z=2.3),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=-60.0))
        self.camera_right_pose = carla.Transform(carla.Location(x=1.3,y=0.0,z=2.3),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=60.0))
        return

    def sensors(self):
        """
        Return the sensor list.
        """
        self.pose_def()
        sensors_list = [
            {
                "type": "sensor.camera.rgb",
                "x": self.camera_front_pose.location.x,
                "y": self.camera_front_pose.location.y,
                "z": self.camera_front_pose.location.z,
                "roll": self.camera_front_pose.rotation.roll,
                "pitch": self.camera_front_pose.rotation.pitch,
                "yaw": self.camera_front_pose.rotation.yaw,
                "width": self._rgb_sensor_data["width"],
                "height": self._rgb_sensor_data["height"],
                "fov": self._rgb_sensor_data["fov"],
                "id": "rgb_front",
            },
            {
                "type": "sensor.camera.rgb",
                "x": self.camera_rear_pose.location.x,
                "y": self.camera_rear_pose.location.y,
                "z": self.camera_rear_pose.location.z,
                "roll": self.camera_rear_pose.rotation.roll,
                "pitch": self.camera_rear_pose.rotation.pitch,
                "yaw": self.camera_rear_pose.rotation.yaw,
                "width": self._rgb_sensor_data["width"],
                "height": self._rgb_sensor_data["height"],
                "fov": self._rgb_sensor_data["fov"],
                "id": "rgb_rear",
            },
            {
                "type": "sensor.camera.rgb",
                "x": self.camera_left_pose.location.x,
                "y": self.camera_left_pose.location.y,
                "z": self.camera_left_pose.location.z,
                "roll": self.camera_left_pose.rotation.roll,
                "pitch": self.camera_left_pose.rotation.pitch,
                "yaw": self.camera_left_pose.rotation.yaw,
                "width": self._rgb_sensor_data["width"],
                "height": self._rgb_sensor_data["height"],
                "fov": self._rgb_sensor_data["fov"],
                "id": "rgb_left",
            },
            {
                "type": "sensor.camera.rgb",
                "x": self.camera_right_pose.location.x,
                "y": self.camera_right_pose.location.y,
                "z": self.camera_right_pose.location.z,
                "roll": self.camera_right_pose.rotation.roll,
                "pitch": self.camera_right_pose.rotation.pitch,
                "yaw": self.camera_right_pose.rotation.yaw,
                "width": self._rgb_sensor_data["width"],
                "height": self._rgb_sensor_data["height"],
                "fov": self._rgb_sensor_data["fov"],
                "id": "rgb_right",
            },
            {
                "type": "sensor.lidar.ray_cast",
                "x": self.lidar_pose.location.x,
                "y": self.lidar_pose.location.y,
                "z": self.lidar_pose.location.z,
                "roll": self.lidar_pose.rotation.roll,
                "pitch": self.lidar_pose.rotation.pitch,
                "yaw": self.lidar_pose.rotation.yaw,
                "id": "lidar",
            },
            {
                "type": "sensor.other.imu",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                # "sensor_tick": 0.05,
                "id": "imu",
            },
            {
                "type": "sensor.other.gnss",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                # "sensor_tick": 0.01,
                "id": "gps",
            },
            {"type": "sensor.speedometer", "reading_frequency": 20, "id": "speed"},
        ]
        return sensors_list

    def tick(self, input_data: dict, vehicle_num: int):
        """
        Pre-load raw sensor data
        """
        _vehicle = CarlaDataProvider.get_hero_actor(hero_id=vehicle_num)

        # bev drivable area image
        bev_image = Image.fromarray(BirdViewProducer.as_rgb(
            self.birdview_producer.produce(agent_vehicle=_vehicle, actor_exist=False)
        )) #  (400, 400, 3), Image
        img_c = bev_image.crop([140, 20, 260, 260])
        img_r = np.array(img_c.resize((96, 192))) # (96, 192, 3)
        drivable_area = np.where(img_r.sum(axis=2)>200, 1, 0) # size (192, 96), only 0/1.
        
        # rgb camera data
        rgb_front = cv2.cvtColor(
            input_data["rgb_front_{}".format(vehicle_num)][1][:, :, :3], cv2.COLOR_BGR2RGB
        )
        rgb_left = cv2.cvtColor(
            input_data["rgb_left_{}".format(vehicle_num)][1][:, :, :3], cv2.COLOR_BGR2RGB
        )
        rgb_right = cv2.cvtColor(
            input_data["rgb_right_{}".format(vehicle_num)][1][:, :, :3], cv2.COLOR_BGR2RGB
        )
        rgb_rear = cv2.cvtColor(
            input_data["rgb_rear_{}".format(vehicle_num)][1][:, :, :3], cv2.COLOR_BGR2RGB
        )

        # lidar sensor data
        lidar = input_data["lidar_{}".format(vehicle_num)][1]

        # measurements
        gps = input_data["gps_{}".format(vehicle_num)][1][:2]
        speed = input_data["speed_{}".format(vehicle_num)][1]["move_state"]["speed"]
        compass = input_data["imu_{}".format(vehicle_num)][1][-1]
        if (
            math.isnan(compass) == True
        ):  # It can happen that the compass sends nan for a few frames
            compass = 0.0

        # compute lidar pose in world coordinate
        cur_lidar_pose = carla.Location(x=self.lidar_pose.location.x,
                                            y=self.lidar_pose.location.y,
                                            z=self.lidar_pose.location.z)
        _vehicle.get_transform().transform(cur_lidar_pose)

        # compute camera intrinsic and extrinsic params
        self.intrinsics = get_camera_intrinsic(self._rgb_sensor_data)
        self.lidar2front = get_camera_extrinsic(self.camera_front_pose, self.lidar_pose)
        self.lidar2left = get_camera_extrinsic(self.camera_left_pose, self.lidar_pose)
        self.lidar2right = get_camera_extrinsic(self.camera_right_pose, self.lidar_pose)
        self.lidar2rear = get_camera_extrinsic(self.camera_rear_pose, self.lidar_pose)

        # target waypoint produced by global planner
        pos = self._get_position({"gps": gps})
        next_wp, next_cmd = self._route_planner.run_step(pos, vehicle_num)
        theta = compass + np.pi / 2
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        local_command_point = np.array([next_wp[0] - pos[0], next_wp[1] - pos[1]])
        local_command_point = R.T.dot(local_command_point)
        local_command_point = np.clip(local_command_point, a_min=[-self.config['perception']['detection_range'][1], -self.config['perception']['detection_range'][0]],
                                                                     a_max=[self.config['perception']['detection_range'][2], self.config['perception']['detection_range'][3]])

        # record measurements
        mes = {
            "gps_x": pos[0],
            "gps_y": pos[1],
            "x": pos[1],
            "y": -pos[0],
            "theta": compass,
            "lidar_pose_x": cur_lidar_pose.x,
            "lidar_pose_y": cur_lidar_pose.y,
            "lidar_pose_z": cur_lidar_pose.z,
            "lidar_pose_gps_x": -cur_lidar_pose.y,
            "lidar_pose_gps_y": cur_lidar_pose.x,
            "camera_front_intrinsics": self.intrinsics,
            "camera_front_extrinsics": self.lidar2front,
            "camera_left_intrinsics": self.intrinsics,
            "camera_left_extrinsics": self.lidar2left,
            "camera_right_intrinsics": self.intrinsics,
            "camera_right_extrinsics": self.lidar2right,
            "camera_rear_intrinsics": self.intrinsics,
            "camera_rear_extrinsics": self.lidar2rear,
            "speed": speed,
            "compass": compass,
            "command": next_cmd.value,
            "target_point": local_command_point
        }

        # return pre-loaded sensor data
        result = {
            "rgb_front": rgb_front,
            "rgb_left": rgb_left,
            "rgb_right": rgb_right,
            "rgb_rear": rgb_rear,
            "lidar": lidar,
            "measurements": mes,
            "bev": bev_image,
            "drivable_area": drivable_area
        }
        return result

    # def spawn_rsu(self):
    #     """
    #     spawn rsu and delete old ones
    #     """
    #     if self.step % self.config['RSU']['change_rsu_frame'] == 0:
            
    #         if self.first_generate_rsu:
    #             self.first_generate_rsu = False
    #         else:
    #             # destroy previous rsu sensor except the first entry
    #             [self.rsu[vehicle_num].cleanup() for vehicle_num in range(self.ego_vehicles_num)]
    #             self.rsu=[]
    #         # handle the initialization issue
    #         for vehicle_num in range(self.ego_vehicles_num):
    #             # generate rsu
    #             vehicle = CarlaDataProvider.get_hero_actor(hero_id=vehicle_num)
    #             # spawn rsu to capture data without saving
    #             self.rsu.append(RoadSideUnit(save_path=None,
    #                                         id=int((self.step/self.config['RSU']['change_rsu_frame']+1)*1000+vehicle_num),
    #                                         is_None=(vehicle is None),
    #                                         use_semantic=self.use_semantic))
    #             if vehicle is not None:
    #                 # spawn_loc = get_vehicle_point(vehicle)
    #                 spawn_loc = get_rsu_point(vehicle, height=self.config['RSU']['rsu_height'], lane_side=self.config['RSU']['rsu_lane_side'], distance=self.config['RSU']['rsu_distance'])
    #                 draw_rsu_location_debug(spawn_loc)
    #                 self.rsu[vehicle_num].setup_sensors(parent=None, spawn_point=spawn_loc)
    #     return
    
    # 一个车多个rsu
    def spawn_rsu(self,step):
        """
        spawn rsu and delete old ones
        """
        if self.step % self.config['RSU']['change_rsu_frame'] == 0:
            
            if self.first_generate_rsu:
                self.first_generate_rsu = False
            else:
                # destroy previous rsu sensor except the first entry
                # [self.rsu[vehicle_num].cleanup() for vehicle_num in range(self.ego_vehicles_num)]
                for _ in self.rsu:
                    _.cleanup()
                # self.rsu[1].cleanup()
                
                self.rsu=[]
            # handle the initialization issue
            for vehicle_num in range(self.ego_vehicles_num):
                vehicle = CarlaDataProvider.get_hero_actor(hero_id=vehicle_num)

                # 计算两个对角红绿灯位置
                if vehicle is not None:
                    tl_points = get_rsu_positions_from_four_lights(vehicle)
                    # print("tl_points[0]",tl_points[0])
                    # print("tl_points[1]",tl_points[1])
                else:
                    tl_points = []

                # 至多放置两个 RSU（不足两个则放置可用的）
                for rsu_index in range(min(2, max(1, len(tl_points)))):
                    rsu_id = int((self.step / self.config['RSU']['change_rsu_frame'] + 1) * 1000 + vehicle_num * 10 + rsu_index)
                    new_rsu = RoadSideUnit(
                        save_path=None,
                        id=rsu_id,
                        is_None=(vehicle is None),
                        use_semantic=self.use_semantic
                    )
                    self.rsu.append(new_rsu)

                    if vehicle is not None:
                        if rsu_index < len(tl_points):
                            spawn_loc = tl_points[rsu_index]
                        else:
                            # 兜底：若未找到两个红绿灯，则使用原先策略
                            spawn_loc = get_rsu_point2(vehicle)
                    else:
                        spawn_loc = None

                    if spawn_loc is not None:
                        draw_rsu_location_debug(spawn_loc)
                    new_rsu.setup_sensors(parent=None, spawn_point=spawn_loc)
            # print(f"rsu:{len(self.rsu)}")
        return
    
    
    def spawn_cav(self,step):
        """
        spawn rsu and delete old ones
        """
        if self.step % self.config['RSU']['change_rsu_frame'] == 0:
            world = CarlaDataProvider.get_world()
            vehicles=world.get_actors().filter('vehicle.*')
                
                # for d in self.occlusion_pairs:
                #     print(d)
                # 为每辆车生成两个 RSU
            match_id=-1
            match_id_list=[]
            for vehicle in vehicles:  # 0 和 1 分别代表两个 RSU
                    # 生成唯一ID（例如：vehicle_num * 10 + rsu_index 保证不重复）
                    # print(self.scenario_v2x_data["occlusion_pairs"][0][2])
                for i in self.scenario_v2x_data["occlusion_pairs"][0][2]:
                    if i==1: 
                        continue
                    if i in self.id_dic.keys():
                        # print(self.id_dic.keys())
                        # print(i)
                        # print(self.id_dic[i])
                        if vehicle.id== self.id_dic[i]:
                            # print("选中了id",i)
                            match_id=vehicle.id
                            match_id_list.append(vehicle.id)
            # print("id_list",match_id_list)
            
            if self.first_generate_cav:
                self.first_generate_cav = False
            else:
                # destroy previous rsu sensor except the first entry
                # [self.rsu[vehicle_num].cleanup() for vehicle_num in range(self.ego_vehicles_num)]
                for _ in self.cav:
                    _.cleanup()
                # if len(self.cav) != 0:
                #     # print(len(self.cav))
                #     self.cav[0].cleanup()
                # self.rsu[1].cleanup()
                
            self.cav=[]
            # handle the initialization issue
            for vehicle_num in range(self.ego_vehicles_num):
                world = CarlaDataProvider.get_world()
                vehicles=world.get_actors().filter('vehicle.*')
                
                # for d in self.occlusion_pairs:
                #     print(d)
                # 为每辆车生成两个 RSU
                if match_id==-1:
                    # print("选择最近的")
                    rsu_id = int((self.step / self.config['RSU']['change_rsu_frame'] + 1) * 1000 + vehicle_num * 10 )
                    
                    # 创建 RSU 实例
                    new_rsu = RoadSideUnit(
                        save_path=None,
                        id=rsu_id,
                        is_None=(vehicle is None),
                        use_semantic=self.use_semantic
                    )
                    self.cav.append(new_rsu)  # 添加到全局列表
                    spawn_loc=get_vehicle_point(CarlaDataProvider.get_hero_actor(hero_id=vehicle_num))
                    if spawn_loc !=None:
                        draw_rsu_location_debug(spawn_loc)
                        
                        # 设置传感器
                    new_rsu.setup_sensors(parent=None, spawn_point=spawn_loc)
                    return
                for vehicle in vehicles:  # 0 和 1 分别代表两个 RSU
                    # print("选择json")
                    # 生成唯一ID（例如：vehicle_num * 10 + rsu_index 保证不重复）
                    if match_id != vehicle.id:
                        continue
                    # print("vehicle:",vehicle.get_location())
                    rsu_id = int((self.step / self.config['RSU']['change_rsu_frame'] + 1) * 1000 + vehicle_num * 10 )
                    
                    # 创建 RSU 实例
                    new_rsu = RoadSideUnit(
                        save_path=None,
                        id=rsu_id,
                        is_None=(vehicle is None),
                        use_semantic=self.use_semantic
                    )
                    self.cav.append(new_rsu)  # 添加到全局列表

                    if vehicle is not None:
                        # 为两个 RSU 设置不同位置（示例：左右偏移）
                        spawn_loc = carla.Location(
        x=vehicle.get_location().x,
        y=vehicle.get_location().y,
        z=vehicle.get_location().z+5    )
                        
                        # spawn_loc=get_ve_point(vehicle, height=self.config['RSU']['rsu_height'], lane_side=self.config['RSU']['rsu_lane_side'], distance=self.config['RSU']['rsu_distance'])             
                    # spawn_loc = get_rsu_point(vehicle, height=self.config['RSU']['rsu_height'], lane_side=self.config['RSU']['rsu_lane_side'], distance=self.config['RSU']['rsu_distance'])             

                        # 调试绘制位置
                    if spawn_loc !=None:
                        draw_rsu_location_debug(spawn_loc)
                        
                        # 设置传感器
                    new_rsu.setup_sensors(parent=None, spawn_point=spawn_loc)
                    break
        # print(f"cav:{len(self.cav)}")
        return
    
    @torch.no_grad()
    def run_step(self, input_data: dict, timestamp):
        """
        Execute one step of navigation.
        Args:
            input_data: raw sensor data from ego vehicle
        Returns: 
            control_all: control_all[i] represents control signal of the ith vehicle
        """
        # print(self.occlusion_pairs)
        
        # initialization before starting
        
        if not self.initialized:
            self._init()
        self.step += 1
        
        # spawn the rsu.
        self.spawn_rsu(self.step)
        self.spawn_cav(self.step)

        rsu_data = []
        
        
        # If the frame is skipped.
        if self.step % self.config['simulation']['skip_frames'] != 0 and self.step > self.config['simulation']['skip_frames']:
            # return the previous control signal.   
            return self.infer.prev_control

        # capture a list of sensor data from rsu
        if self.step % self.config['RSU']['change_rsu_frame'] != 0:
            # print(self.step)
            for vehicle_num in range(self.ego_vehicles_num):
                if CarlaDataProvider.get_hero_actor(hero_id=vehicle_num) is not None:
                    # if self.step<8 or self.step%8==0:
                    #     rsu_data.append(
                    #         self.rsu[vehicle_num].process(self.rsu[vehicle_num].tick(),is_train=False)
                    #     ) 
                    # else:
                    #     rsu_data.append(
                    #         self.rsu[vehicle_num+1].process(self.rsu[vehicle_num].tick(),is_train=False)
                    #     )
                    # print(len(self.rsu))
                    dic=self.rsu[vehicle_num].tick()
                    # rsu_data.append(self.rsu[vehicle_num].process(dic,is_train=True))
                    rsu_data.append(self.cav[vehicle_num].process(self.cav[vehicle_num].tick(),is_train=True))
                    # # rsu_data.append(None)
                    # rsu_data.append(self.rsu[vehicle_num+1].process(self.rsu[vehicle_num+1].tick(),is_train=True))
                    # self.rsu[vehicle_num].process(self.rsu[vehicle_num].tick(),is_train=True)
                else:
                    rsu_data.append(None)

                # print(len(rsu_data))

        # capture a list of sensor data from ego vehicles 
        
        ego_data = [
            self.tick(input_data, vehicle_num)
            if CarlaDataProvider.get_hero_actor(hero_id=vehicle_num) is not None
            else None
            for vehicle_num in range(self.ego_vehicles_num)
        ]
        '''
        ego_data = [
            # 车辆0的数据（存在）
            {
                "rgb_front": array([[[255, 255, 255], ...]], shape=(600, 800, 3)),
                "rgb_left": array([[[255, 255, 255], ...]], shape=(600, 800, 3)),
                "rgb_right": array([[[255, 255, 255], ...]], shape=(600, 800, 3)),
                "rgb_rear": array([[[255, 255, 255], ...]], shape=(600, 800, 3)),
                "lidar": array([[1.2, 3.4, 5.6, 0.8], ...], shape=(N, 4)),
                "measurements": {
                    "gps_x": 123.45,
                    "gps_y": 67.89,
                    "x": 67.89,
                    "y": -123.45,
                    "theta": 1.57,
                    "lidar_pose_x": 124.56,
                    "lidar_pose_y": 68.90,
                    "lidar_pose_z": 1.85,
                    "lidar_pose_gps_x": -68.90,
                    "lidar_pose_gps_y": 124.56,
                    "camera_front_intrinsics": [[...], [...], [...]],
                    "camera_front_extrinsics": [[...], [...], [...], [...]],
                    # ... 其他相机参数
                    "speed": 5.6,
                    "compass": 1.57,
                    "command": 4,  # 例如：LANE_FOLLOW
                    "target_point": [10.5, 0.3]
                },
                "bev": <PIL.Image object>,      # 400×400鸟瞰图
                "drivable_area": array([[1, 0, 1, ...]], shape=(192, 96))
            },
            
            # 车辆1的数据（不存在）
            None
        ]

        '''
        
        control_all = []

        if self.config['planning']['core_method'] == 'MotionNet':
            # print(dict(ego_data))
            # print(f"rsu_data_num:{len(rsu_data)}")
            control_all = self.infer.get_action_from_list_inter(car_data_raw=ego_data,
                                                            rsu_data_raw=rsu_data,
                                                            step=self.step,
                                                            timestamp=timestamp)

        ### return the control signal in list format.
        return control_all

    def destroy(self):
        try:
            del self.perception_model
            del self.planning_model
        except:
            print('delete model failed')

    def clean_rsu_single(self,vehicle_num):
        self.rsu[vehicle_num].cleanup()
        self.rsu[vehicle_num+1].cleanup()
        # if hasattr(self, 'rsu_visual_actors'):
        #     [actor.destroy() for actor in self.rsu_visual_actors]
        return
      
    def clean_rsu(self):
        [self.clean_rsu_single(vehicle_num) for vehicle_num in range(self.ego_vehicles_num)]
        # if hasattr(self, 'rsu_visual_actors'):
        #     [actor.destroy() for actor in self.rsu_visual_actors]
        return