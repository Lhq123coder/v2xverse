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

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from leaderboard.sensors.fixed_sensors import RoadSideUnit, CAVUnit, get_rsu_point
# from leaderboard.utils.intersect_trace import get_transform

from leaderboard.sensors.fixed_sensors import draw_location_debug

from leaderboard.autoagents import autonomous_agent

from opencood.tools import train_utils, inference_utils
from opencood.tools.train_utils import create_model as create_perception_model
from opencood.tools.train_utils import load_saved_model as load_perception_model
from opencood.data_utils.datasets import build_dataset

from common.registry import build_object_within_registry_from_config as build_planning_model
from common.io import load_config_from_yaml

from codriving import CODRIVING_REGISTRY
from codriving.models.model_decoration import decorate_model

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
        # self.occlusion_pairs = []
        self.scenario_v2x_data=scenario_v2x_data
        # print(f"scenario_v2x_data:{scenario_v2x_data}")
        super().__init__(path_to_conf_file=path_to_conf_file, 
                        ego_vehicles_num=ego_vehicles_num)
        # pdb.set_trace()
        
    def setup(self, path_to_conf_file, ego_vehicles_num):
    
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
        self.config['perception']['perception_hypes'] = perception_hypes
        # self.config.perception_hypes = perception_hypes
        
        # pose noise
        # np.random.seed(30330)
        # torch.manual_seed(10000)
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
        # WaypointPlanner_e2e
        planning_model_config = planner_config['model']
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
        
        # 激活LiDAR噪声
        # print("初始化LiDAR噪声模块...")
        # try:
        #     # 设置噪声严重程度 (1-5, 1最轻微, 5最严重)
        #     self.set_corruption_severity(3)
            
        #     # 激活LiDAR噪声类型
        #     # 可用的噪声类型: 'crosstalk', 'density_decay', 'cutout', 'gaussian', 'uniform', 'impulse', 'fov_filter'
        #     active_corruptions = ['gaussian', 'uniform']  # 激活高斯噪声和均匀噪声
        #     self.set_active_lidar_corruptions(active_corruptions)
            
        #     print(f"✓ LiDAR噪声已激活: {active_corruptions}")
        #     print(f"✓ 噪声严重程度: 3")
        # except Exception as e:
        #     print(f"✗ 激活LiDAR噪声失败: {e}")
        #     print("  将继续运行，但不添加噪声")


    def _init(self):
        """
        initialization before the first step of simulation
        """
        # _route_planner.run_step() 依赖于 interpolate_trajectory() 的结果
        self._route_planner = RoutePlanner(2.0, 10.0)
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True
        self.first_generate_rsu = True
        self.first_generate_cav=True
        self.first_generate_cav_near=True
        self.cav = []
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
        self.lidar_pose = carla.Transform(carla.Location(x=0.0,y=0.0,z=2.5),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=-90.0))
        self.camera_front_pose = carla.Transform(carla.Location(x=0.0,y=0.0,z=4.0),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=0.0))
        self.camera_rear_pose = carla.Transform(carla.Location(x=0.0,y=0.0,z=4.0),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=180.0))
        self.camera_left_pose = carla.Transform(carla.Location(x=0.0,y=0.0,z=4.0),
                                        carla.Rotation(roll=0.0,pitch=0.0,yaw=-60.0))
        self.camera_right_pose = carla.Transform(carla.Location(x=0.0,y=0.0,z=4.0),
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

        # 对ego LiDAR数据添加所有类型的噪声（暂时关闭）
        # try:
        #     from corruption.LiDAR_corruptions import (
        #         lidar_crosstalk_noise, density_dec_global, cutout_local,
        #         gaussian_noise, uniform_noise, impulse_noise, fov_filter
        #     )
        #     corrupted_lidar = lidar.copy()
        #     corrupted_lidar = lidar_crosstalk_noise(corrupted_lidar, severity=5)
        #     corrupted_lidar = density_dec_global(corrupted_lidar, severity=5)
        #     corrupted_lidar = cutout_local(corrupted_lidar, severity=5)
        #     corrupted_lidar = gaussian_noise(corrupted_lidar, severity=5)
        #     corrupted_lidar = uniform_noise(corrupted_lidar, severity=5)
        #     corrupted_lidar = impulse_noise(corrupted_lidar, severity=5)
        #     corrupted_lidar = fov_filter(corrupted_lidar, severity=5)
        #     lidar = corrupted_lidar
        # except Exception as e:
        #     pass

        # measurements
        gps = input_data["gps_{}".format(vehicle_num)][1][:2]
        speed = input_data["speed_{}".format(vehicle_num)][1]["move_state"]["speed"]
        compass = input_data["imu_{}".format(vehicle_num)][1][-1]
        if (
            math.isnan(compass) == True
        ):  # It can happen that the compass sends nan for a few frames
            compass = 0.0

        # _ego_yaw = _vehicle.get_transform().rotation.yaw
        # _ego_loc = _vehicle.get_transform().location
        # print(f"[EGO {vehicle_num}] yaw={_ego_yaw:.1f}° compass(IMU)={compass:.3f} "
        #       f"-rad(yaw)={-np.radians(_ego_yaw):.3f} "
        #       f"loc=({_ego_loc.x:.1f},{_ego_loc.y:.1f})")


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
        next_wp, next_cmd = self._route_planner.run_step(pos, vehicle_num) # 全局规划器生成下一个航点 {其实就是查询interpolate_trajectory()里面的一个点}

        # 将航点转换到车辆局部坐标系
        theta = compass + np.pi / 2
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        local_command_point = np.array([next_wp[0] - pos[0], next_wp[1] - pos[1]])
        local_command_point = R.T.dot(local_command_point)
        # 裁剪到检测范围内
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
    # '''
    def spawn_rsu_last(self):
        """
        spawn rsu and delete old ones
        """
        if self.step % self.config['RSU']['change_rsu_frame'] == 0:
            if self.first_generate_rsu:
                self.first_generate_rsu = False
            else:
                # destroy previous rsu sensor except the first entry
                [self.rsu[vehicle_num].cleanup() for vehicle_num in range(self.ego_vehicles_num)]
                self.rsu=[]
            # handle the initialization issue
            for vehicle_num in range(self.ego_vehicles_num):
                # generate rsu
                vehicle = CarlaDataProvider.get_hero_actor(hero_id=vehicle_num)
                # spawn rsu to capture data without saving
                self.rsu.append(RoadSideUnit(save_path=None,
                                            id=int((self.step/self.config['RSU']['change_rsu_frame']+1)*1000+vehicle_num),
                                            is_None=(vehicle is None),
                                            use_semantic=self.use_semantic))
                if vehicle is not None:
                    spawn_loc = get_rsu_point(vehicle, height=self.config['RSU']['rsu_height'], lane_side=self.config['RSU']['rsu_lane_side'], distance=self.config['RSU']['rsu_distance'])
                    self.rsu[vehicle_num].setup_sensors(parent=None, spawn_point=spawn_loc)
        return
    # '''
    def spawn_rsu(self, step):
        """
        Spawn RSU sensors at positions defined in scenario_v2x_data['rsu_list'].
        Each entry: OrderedDict with keys 'id', 'x', 'y', 'z', etc.
        RSU height is added from config['RSU']['rsu_height'].
        """
        if not self.first_generate_rsu:
            return
        self.first_generate_rsu = False

        rsu_list = self.scenario_v2x_data.get("rsu_list", [])

        self.rsu = []
        if not rsu_list:
            return

        rsu_height = self.config['RSU'].get('rsu_height', 7.5)
        # print(f"rsu_height : {rsu_height}")
        for rsu_index, rsu_info in enumerate(rsu_list):
            rsu_id = 1000 + rsu_index
            new_rsu = RoadSideUnit(
                save_path=None,
                id=rsu_id,
                is_None=False,
                use_semantic=self.use_semantic
            )
            spawn_loc = carla.Location(
                x=float(rsu_info['x']),
                y=float(rsu_info['y']),
                z=float(rsu_info['z']) + rsu_height
            )
            
            # print(f"RSU {rsu_index} spawn at: x={spawn_loc.x:.2f}, y={spawn_loc.y:.2f}, z={spawn_loc.z:.2f}")
            draw_location_debug(spawn_loc)
            new_rsu.setup_sensors(parent=None, spawn_point=spawn_loc)
            self.rsu.append(new_rsu)
            break
        return
 
    def spawn_cav(self, step):
        """
        Spawn CAV sensors attached to target cooperative vehicles.
        Uses CAVUnit with ego-style vehicle-mounted sensor configuration.
        """
        if not self.first_generate_cav:
            return
        self.first_generate_cav = False
    
        match_id_list = []
        for key, value in self.scenario_v2x_data['vehcile_id'].items():
            if key in self.scenario_v2x_data["occlusion_pairs"][0][2] and value:
                match_id_list.append(value)

        self.cav = []
        if not match_id_list:
            return

        # 提前获取世界车辆，避免在循环内重复调用拖慢帧率
        world = CarlaDataProvider.get_world()
        vehicles = world.get_actors().filter('vehicle.*')

        # 遍历找车并挂载传感器
        for target_id in match_id_list:
            # 最多只生成 2 辆 CAV
            if len(self.cav) >= 1:
                break

            for vehicle in vehicles:
                if target_id == vehicle.id:
                    cav_id = 2000 + len(self.cav)
                    lidar_z = 2.5  # 与ego车辆LiDAR高度一致（ego: z=2.5）
                    print(f"Lidar z: {lidar_z:.2f}m (matched to ego)")
                    
                    # 创建标准车载 CAV
                    new_cav = CAVUnit(
                        save_path=None,
                        id=cav_id,
                        is_None=False,
                        use_semantic=self.use_semantic
                    )
                    # 将传感器 attach 到目标车辆上，自动跟随车辆运动和朝向
                    new_cav.setup_sensors(parent=vehicle, lidar_z=lidar_z)
                    self.cav.append(new_cav)
                    break
        return
    
    def spawn_cav_near(self, step):
        """
        每4帧计算一次，找到距离ego最近的两辆车
        CAV只初始化一次，之后只更新目标车辆，不重建CAV传感器
        """
        # 每4帧执行一次
        if step % 4 != 0:
            return

        # 获取ego车辆
        ego = CarlaDataProvider.get_hero_actor(hero_id=0)
        if ego is None:
            return

        ego_loc = ego.get_location()

        # 获取世界中的所有车辆
        world = CarlaDataProvider.get_world()
        vehicles = world.get_actors().filter('vehicle.*')

        # 计算每辆车到ego的距离
        vehicle_distances = []
        for vehicle in vehicles:
            # 排除ego自身
            if vehicle.id == ego.id:
                continue
            vehicle_type = vehicle.type_id.lower()
            # 排除自行车、摩托车等类型
            if any(exclude_type in vehicle_type for exclude_type in ['bike', 'motorcycle', 'tricycle', 'cycle', 'ebike', 'scooter']):
                continue
            # 计算距离
            dist = vehicle.get_transform().location.distance(ego_loc)
            vehicle_distances.append((vehicle.id, dist, vehicle))

        # 按距离排序，只保留10m以内的车辆，最多取2辆
        vehicle_distances.sort(key=lambda x: x[1])
        nearest_vehicles = [(vid, dist, v) for vid, dist, v in vehicle_distances if dist <= 10.0][:2]

        # 第一次初始化CAV（只在step=0时）
        if not hasattr(self, '_cav_initialized') or not self._cav_initialized:
            self._cav_initialized = True
            self._cav_target_ids = []

            # 清理旧的CAV传感器
            for cav in self.cav:
                cav.cleanup()
            self.cav = []

            # 为最近的车辆创建CAVUnit
            for vid, dist, vehicle in nearest_vehicles:
                cav_id = 2000 + len(self.cav)
                extent_z = vehicle.bounding_box.extent.z
                vehicle_height = 2 * extent_z
                lidar_z = vehicle_height + 0.4 + 1.0

                new_cav = CAVUnit(
                    save_path=None,
                    id=cav_id,
                    is_None=False,
                    use_semantic=self.use_semantic
                )
                new_cav.setup_sensors(parent=vehicle, lidar_z=lidar_z)
                self.cav.append(new_cav)
                self._cav_target_ids.append(vid)

        # 之后每4帧只更新目标车辆（不重建CAV，只重新attach）
        else:
            current_target_ids = [vid for vid, dist, vehicle in nearest_vehicles]
            # 如果目标车辆变了，完全重建CAV（使用新id避免重复注册传感器tag）
            if current_target_ids != self._cav_target_ids:
                # 清理所有旧CAV传感器
                for cav in self.cav:
                    cav.cleanup()
                self.cav = []
                self._cav_target_ids = []

                # 为新的目标车辆创建新的CAV（使用不同的cav_id避免tag冲突）
                for vid, dist, vehicle in nearest_vehicles:
                    # 使用递增的cav_id确保不重复
                    cav_id = 2000 + len(self.cav)
                    extent_z = vehicle.bounding_box.extent.z
                    vehicle_height = 2 * extent_z
                    lidar_z = vehicle_height + 0.4 + 1.0

                    new_cav = CAVUnit(
                        save_path=None,
                        id=cav_id,
                        is_None=False,
                        use_semantic=self.use_semantic
                    )
                    new_cav.setup_sensors(parent=vehicle, lidar_z=lidar_z)
                    self.cav.append(new_cav)
                    self._cav_target_ids.append(vid)

        return
    
    @torch.no_grad()
    def run_step(self, input_data: dict, timestamp):
        # pdb.set_trace()
        """
        Execute one step of navigation.
        Args:
            input_data: raw sensor data from ego vehicle
        Returns: 
            control_all: control_all[i] represents control signal of the ith vehicle
        """

        # initialization before starting
        if not self.initialized:
            self._init()
        self.step += 1

        # spawn the rsu.
        # self.spawn_rsu(self.step)
        # 动态CAV更新 - 禁用以避免tensor大小不匹配问题
        # 可以在scenario_v2x_data准备好后再启用
        # self.spawn_cav(self.step)
        # if self.step > 10:
        self.spawn_cav_near(self.step)
        rsu_data = []
        skip_frames = self.config['simulation']['skip_frames']

        # If the frame is skipped. return the previous control signal.
        # 但如果 V2X 刹车保持激活，中间帧也要刹车减速
        if self.step % skip_frames != 0 and self.step > skip_frames:
            if getattr(self.infer, '_v2x_brake_active', False):
                # V2X 刹车保持期间，中间帧也用 prev_control（已含刹车信号）
                return self.infer.prev_control
            return self.infer.prev_control
        
        # capture a list of sensor data from rsu
        if self.step > 1:
            # RSU data
            for rsu_sensor in self.rsu:
                if rsu_sensor is not None:
                    # print(f"rsu取前缓存 :{rsu_sensor.sensor_interface._new_data_buffers.qsize()}")
                    data = None
                    while rsu_sensor.sensor_interface._new_data_buffers.qsize() > 1:
                        data = rsu_sensor.tick()
                    if data is not None:
                        # RSU数据不加噪声（根据用户要求）
                        rsu_data.append(rsu_sensor.process(data, is_train=True))
                    else:
                        rsu_data.append(None)
            # CAV data - 确保所有CAV数据都有效才添加
            min_buffer_size = 2  # 需要至少2个数据帧才能处理
            valid_cav_count = 0
            for cav_sensor in self.cav:
                if cav_sensor is not None:
                    # 检查缓冲区是否有足够的数据
                    buffer_size = cav_sensor.sensor_interface._new_data_buffers.qsize()
                    if buffer_size >= min_buffer_size:
                        while cav_sensor.sensor_interface._new_data_buffers.qsize() > 1:
                            data = cav_sensor.tick()
                        
                        # 对CAV数据添加所有类型的噪声（暂时关闭）
                        # try:
                        #     from corruption.LiDAR_corruptions import (
                        #         lidar_crosstalk_noise, density_dec_global, cutout_local,
                        #         gaussian_noise, uniform_noise, impulse_noise, fov_filter
                        #     )
                        #     lidar_key = f"cav_{cav_sensor.id}_lidar"
                        #     if lidar_key in data:
                        #         lidar_data = data[lidar_key]
                        #         if isinstance(lidar_data, tuple) and len(lidar_data) >= 2:
                        #             timestamp, pointcloud = lidar_data[0], lidar_data[1]
                        #             corrupted_pointcloud = pointcloud.copy()
                        #             corrupted_pointcloud = lidar_crosstalk_noise(corrupted_pointcloud, severity=5)
                        #             corrupted_pointcloud = density_dec_global(corrupted_pointcloud, severity=5)
                        #             corrupted_pointcloud = cutout_local(corrupted_pointcloud, severity=5)
                        #             corrupted_pointcloud = gaussian_noise(corrupted_pointcloud, severity=5)
                        #             corrupted_pointcloud = uniform_noise(corrupted_pointcloud, severity=5)
                        #             corrupted_pointcloud = impulse_noise(corrupted_pointcloud, severity=5)
                        #             corrupted_pointcloud = fov_filter(corrupted_pointcloud, severity=5)
                        #             data[lidar_key] = (timestamp, corrupted_pointcloud)
                        # except Exception as e:
                        #     pass
                        
                        processed_data = cav_sensor.process(data, is_train=True)
                        if processed_data is not None:
                            rsu_data.append(processed_data)
                            valid_cav_count += 1
                        # else:
                        #     rsu_data.append(None)
                    # else:
                    #     # 缓冲区数据不够，跳过这个CAV
                    #     rsu_data.append(None)
                # else:
                #     rsu_data.append(None)
            
            # 如果CAV数量变化导致rsu_data长度不一致，需要调整
            # 确保要么所有CAV都有效，要么返回空列表
            if valid_cav_count > 0 and valid_cav_count != len(self.cav):
                # 有些CAV数据还没准备好，只保留有效的
                pass  # 继续处理已有的数据

            # 兜底对齐：如果你后端的 MotionNet 严格要求 rsu_data 必须是固定长度（比如必须传2个），
            # 如果没找到那么多车，用 None 补齐
            # while len(rsu_data) < 2:
            #     rsu_data.append(None)

        # capture a list of sensor data from ego vehicles 
        ego_data = [
            self.tick(input_data, vehicle_num)
            if CarlaDataProvider.get_hero_actor(hero_id=vehicle_num) is not None
            else None
            for vehicle_num in range(self.ego_vehicles_num)
        ]

        control_all = []

        if self.config['planning']['core_method'] == 'MotionNet':
            control_all = self.infer.get_action_from_list_inter(car_data_raw=ego_data,
                                                            rsu_data_raw=rsu_data,
                                                            # rsu_data_raw=[],
                                                            step=self.step,
                                                            timestamp=timestamp)

        ### return the control signal in list format.
        # pdb.set_trace()
        return control_all
    

    def destroy(self):
        try:
            del self.perception_model
            del self.planning_model
        except:
            print('delete model failed')

    def clean_rsu_single(self,vehicle_num):
        # self.rsu[vehicle_num].cleanup()
        return
      
    def clean_rsu(self):
        # [self.clean_rsu_single(vehicle_num) for vehicle_num in range(self.ego_vehicles_num)]
        for cav in self.cav:
            cav.cleanup()
        for rsu in self.rsu:
            rsu.cleanup()
        return