import os
import copy
import re
import io
import logging
import json
import random
import numpy as np
import torch
import carla
import cv2
import math
import datetime
import pathlib
import torch.utils.data as data
from torchvision import transforms
from PIL import Image
from skimage.measure import block_reduce
import time
from typing import OrderedDict
from opencood.visualization import simple_vis_multiclass
import matplotlib.pyplot as plt
from team_code.planner import RoutePlanner
import torch.nn.functional as F
import pygame
import queue

import pdb

from agents.navigation.local_planner import RoadOption

from team_code.v2x_controller import V2X_Controller
from team_code.eval_utils import turn_traffic_into_bbox_fast
from team_code.render_v2x import render, render_self_car, render_waypoints
from team_code.v2x_utils import (generate_relative_heatmap, 
				 generate_heatmap, generate_det_data,
				 get_yaw_angle, boxes_to_corners_3d, get_points_in_rotated_box_3d  # visibility related functions
				 )

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from opencood.tools import train_utils
from opencood.tools import train_utils, inference_utils
# from opencood.visualization import vis_utils, my_vis, simple_vis_multiclass
# from opencood.visualization import vis_utils, my_vis, simple_vis_multiclass,vis_online
from team_code.vis_online2 import visualize as vis_online_visualize, filter_infer_result_to_single_idx

def _flatten_pred_boxes(result):
	"""Convert multi-class pred_box_tensor list to single tensor. Returns None if empty."""
	boxes = result.get('pred_box_tensor', None)
	if boxes is None:
		return None
	if isinstance(boxes, list):
		valid = [b for b in boxes if b is not None and b.shape[0] > 0]
		if len(valid) == 0:
			return None
		return torch.cat(valid, dim=0)
	return boxes if boxes.shape[0] > 0 else None

def calc_bev_iou_matrix(ego_boxes, cav_boxes_ego):
	"""
	Calculate 2D BEV IoU between ego and CAV boxes (both in ego coordinate system).
	Returns list of (ego_idx, cav_idx, iou, overlap_ratio_ego, overlap_ratio_cav, overlap_cx, overlap_cy).
	"""
	try:
		from shapely.geometry import Polygon
	except ImportError:
		return []
	if ego_boxes is None or cav_boxes_ego is None:
		return []
	ego_np = ego_boxes.cpu().numpy()
	cav_np = cav_boxes_ego.cpu().numpy()
	results = []
	for i in range(ego_np.shape[0]):
		poly1 = Polygon(ego_np[i, :4, :2])
		if not poly1.is_valid:
			continue
		for j in range(cav_np.shape[0]):
			poly2 = Polygon(cav_np[j, :4, :2])
			if not poly2.is_valid:
				continue
			inter = poly1.intersection(poly2).area
			if inter > 0:
				union = poly1.union(poly2).area
				iou = inter / union if union > 0 else 0
				ratio_ego = inter / poly1.area if poly1.area > 0 else 0
				ratio_cav = inter / poly2.area if poly2.area > 0 else 0
				overlap_center = poly1.intersection(poly2).centroid
				results.append((i, j, iou, ratio_ego, ratio_cav, overlap_center.x, overlap_center.y))
	return results

####### Input: raw_data, N(actor)+M(RSU)
####### Output: actors action, N(actor)
####### Generate the action with the trained model.

SAVE_PATH = os.environ.get("SAVE_PATH", 'eval')
os.environ["SDL_VIDEODRIVER"] = "dummy"

def _numpy(carla_vector, normalize=False):
    result = np.float32([carla_vector.x, carla_vector.y])

    if normalize:
        return result / (np.linalg.norm(result) + 1e-4)

    return result

def _location(x, y, z):
    return carla.Location(x=float(x), y=float(y), z=float(z))

def _orientation(yaw):
    return np.float32([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])

def get_collision(p1, v1, p2, v2):
    A = np.stack([v1, -v2], 1)
    b = p2 - p1

    if abs(np.linalg.det(A)) < 1e-3:
        return False, None

    x = np.linalg.solve(A, b)
    collides = all(x >= 0) and all(x <= 1)  # how many seconds until collision

    return collides, p1 + x[0] * v1

class DisplayInterface(object):
	def __init__(self):
		self._width = 1500 # 2300
		self._height = 1100
		self._surface = None	# 综合可视化图像jpg，包含RGB、激光雷达、鸟瞰图等。
		pygame.init()
		pygame.font.init()
		self._clock = pygame.time.Clock()
		self._display = pygame.display.set_mode(
			(self._width, self._height), pygame.HWSURFACE | pygame.DOUBLEBUF
		)
		pygame.display.set_caption("V2X Agent")

	# 绘制并显示界面。
	def run_interface(self, input_data):
		rgb = input_data['rgb']
		# 确保rgb图像宽度为500（用于左侧面板fallback）
		if rgb is not None and rgb.shape[1] != 500:
			rgb = cv2.resize(rgb, (500, 1100))
		map_img = input_data.get('map', None)
		bev_detection = input_data.get('bev_detection', None)
		ego_only_image = input_data.get('ego_only_image', None)
		cav0_only_image = input_data.get('cav0_only_image', None)
		surface = np.zeros((self._height, self._width, 3),np.uint8) # np.zeros((600, 2300, 3),np.uint8)	# 600x2300x3 的图像。

		# 布局: 左(0-500)=Ego感知, 中(500-1000)=CAV0感知, 右(1000-1500)=融合结果
		panel_width = 500

		# 左侧: Ego感知
		if ego_only_image is not None:
			surface[:, :panel_width] = ego_only_image
		else:
			surface[:, :panel_width] = rgb if rgb is not None else np.zeros((1100, 500, 3), np.uint8)

		# 中间: CAV0感知
		if cav0_only_image is not None:
			surface[:, panel_width:panel_width*2] = cav0_only_image
		elif map_img is not None:
			# map_img可能是300宽，需要resize到500
			if map_img.shape[1] != panel_width:
				map_img = cv2.resize(map_img, (panel_width, self._height))
			surface[:, panel_width:panel_width*2] = map_img
		else:
			surface[:, panel_width:panel_width*2] = np.zeros((1100, 500, 3), np.uint8)

		# 右侧: 融合结果
		if bev_detection is not None:
			surface[:, panel_width*2:panel_width*3] = bev_detection

		# 白色分隔线
		surface[:, 498:502] = 255  # Ego和CAV0之间
		surface[:, 998:1002] = 255  # CAV0和融合结果之间

		# display image
		self._surface = pygame.surfarray.make_surface(surface.swapaxes(0, 1))
		if self._surface is not None:
			self._display.blit(self._surface, (0, 0))

		pygame.display.flip()
		pygame.event.get()
		return surface

	def _quit(self):
		pygame.quit()

class BasePreprocessor(object):
    """
    Basic Lidar pre-processor.
    Parameters
    ----------
    preprocess_params : dict
        The dictionary containing all parameters of the preprocessing.
    train : bool
        Train or test mode.
    """

    def __init__(self, preprocess_params, train):
        self.params = preprocess_params
        self.train = train

class SpVoxelPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(SpVoxelPreprocessor, self).__init__(preprocess_params,
                                                  train)
        try:
            from spconv.utils import VoxelGeneratorV2 as VoxelGenerator
        except:
            from spconv.utils import VoxelGenerator

        self.lidar_range = self.params['cav_lidar_range']
        self.voxel_size = self.params['args']['voxel_size']
        self.max_points_per_voxel = self.params['args']['max_points_per_voxel']

        if train:
            self.max_voxels = self.params['args']['max_voxel_train']
        else:
            self.max_voxels = self.params['args']['max_voxel_test']

        grid_size = (np.array(self.lidar_range[3:6]) -
                     np.array(self.lidar_range[0:3])) / np.array(self.voxel_size)
        self.grid_size = np.round(grid_size).astype(np.int64)

        # use sparse conv library to generate voxel
        self.voxel_generator = VoxelGenerator(
            voxel_size=self.voxel_size,
            point_cloud_range=self.lidar_range,
            max_num_points=self.max_points_per_voxel,
            max_voxels=self.max_voxels
        )

    def preprocess(self, pcd_np):
        data_dict = {}
        voxel_output = self.voxel_generator.generate(pcd_np)
        if isinstance(voxel_output, dict):
            voxels, coordinates, num_points = \
                voxel_output['voxels'], voxel_output['coordinates'], \
                voxel_output['num_points_per_voxel']
        else:
            voxels, coordinates, num_points = voxel_output

        data_dict['voxel_features'] = voxels
        data_dict['voxel_coords'] = coordinates
        data_dict['voxel_num_points'] = num_points

        return data_dict

def transform_2d_points(xyz, r1, t1_x, t1_y, r2, t2_x, t2_y):
    """
    Build a rotation matrix and take the dot product.
    """
    # z value to 1 for rotation
    xy1 = xyz.copy()
    xy1[:, 2] = 1

    c, s = np.cos(r1), np.sin(r1)

    r1_to_world = np.matrix([[c, -s, t1_x], [s, c, t1_y], [0, 0, 1]])

    # np.dot converts to a matrix, so we explicitly change it back to an array
    world = np.asarray(r1_to_world @ xy1.T)

    c, s = np.cos(r2), np.sin(r2)
    r2_to_world = np.matrix([[c, -s, t2_x], [s, c, t2_y], [0, 0, 1]])
    # world frame -> r2 frame
    # if r1==r2, do nothing
    world_to_r2 = np.linalg.inv(r2_to_world)

    out = np.asarray(world_to_r2 @ world).T
    # reset z-coordinate
    out[:, 2] = xyz[:, 2]

    return out

def turn_back_into_theta(input):
    B,K,_,H,W = input.shape
    output = torch.cat([input[:,:,:2],torch.atan2(input[:,:,2:3], input[:,:,-1:]),input[:,:,3:]],dim=2)
    assert output.shape[2] == input.shape[2]
    return output

def turn_traffic_into_map(all_bbox, det_range):
    data_total = []
    for idx in range(1):

        if len(all_bbox) == 0:
            all_bbox = np.zeros((1,4,2))
        # plt.cla()

        fig = plt.figure(figsize=(6, 12), dpi=16)
        plt.gca().xaxis.set_major_locator(plt.NullLocator())
        plt.gca().yaxis.set_major_locator(plt.NullLocator())
        plt.subplots_adjust(top = 1, bottom = 0, right = 1, left = 0, hspace = 0, wspace = 0)
        plt.margins(0,0)
        ax = plt.gca()
        ax.set_facecolor("black")

        plt.xlim((-det_range[2], det_range[3]))
        plt.ylim((-det_range[1], det_range[0]))

        for i in range(len(all_bbox)):
            plt.fill(all_bbox[i,:,0], all_bbox[i,:,1], color = 'white')

        # plt.axis('off')
        # If we haven't already shown or saved the plot, then we need to
        # draw the figure first...
        fig.canvas.draw()

        # Now we can save it to a numpy array.
        data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        # H=192, W=96, 3
        data_total.append(data[:, :, 0])

        plt.close()

    occ_map = np.stack(data_total, axis=0) # B * T_p, H, W
    return occ_map

def x_to_world(pose):
    """
    The transformation matrix from x-coordinate system to carla world system
    Also is the pose in world coordinate: T_world_x

    Parameters
    ----------
    pose : list
        [x, y, z, roll, yaw, pitch], degree
        [x, y, roll], radians
    Returns
    -------
    matrix : np.ndarray
        The transformation matrix.
    """
    x, y, roll= pose[:]
    z = 0
    yaw = 0
    pitch = 0

    # used for rotation matrix
    c_r = np.cos(roll)
    s_r = np.sin(roll)

    matrix = np.identity(4)

    # translation matrix
    matrix[0, 3] = x
    matrix[1, 3] = y
    matrix[2, 3] = z

    # rotation matrix
    matrix[0,0] = c_r
    matrix[0,1] = -s_r
    matrix[1,0] = s_r
    matrix[1,1] = c_r

    return matrix

def get_pairwise_transformation(pose, max_cav):
    """
    Get pair-wise transformation matrix accross different agents.

    Parameters
    ----------
    base_data_dict : dict
        Key : cav id, item: transformation matrix to ego, lidar points.

    max_cav : int
        The maximum number of cav, default 5

    Return
    ------
    pairwise_t_matrix : np.array
        The pairwise transformation matrix across each cav.
        shape: (L, L, 4, 4), L is the max cav number in a scene
        pairwise_t_matrix[i, j] is Tji, i_to_j
    """
    pairwise_t_matrix = np.tile(np.eye(4), (max_cav, max_cav, 1, 1)) # (L, L, 4, 4)

    t_list = []

    # save all transformation matrix in a list in order first.
    for i in range(max_cav):
        lidar_pose = pose[i]
        t_list.append(x_to_world(lidar_pose))  # Twx

    for i in range(len(t_list)):
        for j in range(len(t_list)):
            # identity matrix to self
            if i != j:
                # i->j: TiPi=TjPj, Tj^(-1)TiPi = Pj
                # t_matrix = np.dot(np.linalg.inv(t_list[j]), t_list[i])
                t_matrix = np.linalg.solve(t_list[j], t_list[i])  # Tjw*Twi = Tji
                pairwise_t_matrix[i, j] = t_matrix

    return pairwise_t_matrix

def warp_affine_simple(src, M, dsize,
        align_corners=False):

    B, C, H, W = src.size()
    grid = F.affine_grid(M,
                        [B, C, dsize[0], dsize[1]],
                        align_corners=align_corners).to(src)
    return F.grid_sample(src, grid, align_corners=align_corners)

def warp_image(det_pose, occ_map):
    '''
    det_pose: B, T_p, 3, torch.Tensor
    occ_map: B, T_p, C, H, W, torch.Tensor
    '''
    B, T, C, H, W = occ_map.shape
    occ_fused = []
    for b in range(B):
        pairwise_t_matrix = \
            get_pairwise_transformation(det_pose[b].cpu(), T)
        # t_matrix[i, j]-> from i to j
        pairwise_t_matrix = pairwise_t_matrix[:,:,[0, 1],:][:,:,:,[0, 1, 3]] # [N, N, 2, 3]
        pairwise_t_matrix[...,0,1] = pairwise_t_matrix[...,0,1] * H / W
        pairwise_t_matrix[...,1,0] = pairwise_t_matrix[...,1,0] * W / H
        pairwise_t_matrix[...,0,2] = pairwise_t_matrix[...,0,2] / (12)  #(downsample_rate * discrete_ratio * W) * 2
        pairwise_t_matrix[...,1,2] = pairwise_t_matrix[...,1,2] / (24)

        t_matrix = torch.from_numpy(pairwise_t_matrix[:T, :T, :, :])
        
        neighbor_feature = warp_affine_simple(occ_map[b],
                                        t_matrix[-1, :, :, :],
                                        (H, W))                               
        # print(neighbor_feature.shape)
        occ_fused.append(neighbor_feature)
    
    return torch.stack(occ_fused)

class PnP_infer():
	def __init__(self, config=None, ego_vehicles_num=1, perception_model=None, planning_model=None, perception_dataloader=None, device=None) -> None:
		self.config = config
		# self._hic = DisplayInterface()
		self.ego_vehicles_num = ego_vehicles_num

		self.memory_measurements = [[], [], [], [], []]
		self.memory_actors_data = [[], [], [], [], []]
		self.det_range = [36, 12, 12, 12, 0.25]
		self.max_distance = 36
		self.distance_to_map_center = (self.det_range[0]+self.det_range[1])/2-self.det_range[1]

		#### Voxelization Process
		voxel_args = {
			'args': {
				'voxel_size': [0.125, 0.125, 4], # 
				'max_points_per_voxel': 32,
				'max_voxel_train': 70000,
				'max_voxel_test': 40000
			},
			'cav_lidar_range': [-12, -36, -22, 12, 12, 14]   # x_min, y_min, z_min, x_max, y_max, z_max
		}
		self.voxel_preprocess = SpVoxelPreprocessor(voxel_args, train=False)
	
		self.perception_model = perception_model
		self.planning_model = planning_model
		self.perception_dataloader = perception_dataloader
		self.device=device

		self.perception_memory_bank = [{}]

		self.controller = [V2X_Controller(self.config['control']) for _ in range(self.ego_vehicles_num)]

		self.input_lidar_size = 224
		self.lidar_range = [36, 36, 36, 36]

		self.softmax = torch.nn.Softmax(dim=0)
		self.traffic_meta_moving_avg = np.zeros((ego_vehicles_num, 400, 7))
		self.momentum = self.config['control']['momentum']
		self.prev_lidar = []
		self.prev_control = {}
		self.prev_surround_map = {}
		self.prev_boxes_world = None  # 上一帧检测框的世界坐标，用于跨帧速度估计
		self.prev_boxes_world_corners = None  # 上一帧检测框四角的世界坐标，用于跨帧IoU
		self.prev_pred_gt_ids = None  # 上一帧预测框的GT匹配ID
		self.prev_processed_pred_box = None  # 上一帧的processed_pred_box
		self.prev_step = 0  # 上一帧的step编号
		# per-agent 跨帧追踪状态：{agent_label: {'world_corners': [np.array], 'gt_ids': [int], 'step': int}}
		self.prev_agent_state = {}

		self.pre_raw_data_bank = {}
		############
		###### multi-agent related components
		############

		### generate the save files for images
		self.skip_frames = self.config['simulation']['skip_frames']
		self.save_path = None
		if SAVE_PATH is not None:
			now = datetime.datetime.now()
			string = pathlib.Path(os.environ["ROUTES"]).stem + "_"
			string += "_".join(
				map(
					lambda x: "%02d" % x,
					(now.month, now.day, now.hour, now.minute, now.second),
				)
			)

			print(string)

			self.save_path = pathlib.Path(SAVE_PATH) / string
			self.save_path.mkdir(parents=True, exist_ok=False)
			(self.save_path / "meta").mkdir(parents=True, exist_ok=False)

	def get_action_from_list_inter(self, car_data_raw, rsu_data_raw, step, timestamp):
		'''
		generate the action for N cars from the record data.

		Parameters
		----------
		car_data : list[ dict{}, dict{}, None, ...],
		rsu_data : list[ dict{}, dict{}, None, ...],
		model : trained model, probably we can store it in the initialization.
		step : int, frame in the game, 20hz.
		timestamp : float, time in the game.
	
		Returns
		-------
		controll_all: list, detailed actions for N cars.
		'''

		bev_detection_image = None
		folder_path = None
		vis_raw_path = None
		raw_gt_for_vis = None
		raw_gt_for_match = None
		bev_pcd = None
		
		# ## communication latency, get data from 6 frames past (6*50ms = 300ms)
		# if 'comm_latency' in self.config['simulation']:
		# 	raw_data_dict = {'car_data': car_data_raw, 
		# 					'rsu_data': rsu_data_raw}
		# 	self.pre_raw_data_bank.update({step: raw_data_dict})
		# 	latency_step = self.config['simulation']['comm_latency']

		# 	print('now step:',step)
		# 	print('len_laten_bank:', len(self.pre_raw_data_bank.keys()))
		# 	sorted_keys = sorted(list(self.pre_raw_data_bank.keys()))
		# 	if step > latency_step:
		# 		if step-sorted_keys[0] > latency_step:   
		# 			self.pre_raw_data_bank.pop(sorted_keys[0])
		# 		if step-latency_step in self.pre_raw_data_bank:
		# 			print('实际 step:',step-latency_step)
		# 			raw_data_used = self.pre_raw_data_bank[step-latency_step]
		# 			# print('get data from step:', step-latency_step)
		# 			for i in range(len(car_data_raw)):
		# 				if i > 0:
		# 					car_data_raw[i] = raw_data_used['car_data'][i]
		# 			rsu_data_raw = raw_data_used['rsu_data']
		# 		else:
		# 			print('latency data not found!')
		packet_loss_rate=0.0
		if 'comm_latency' in self.config['simulation']:
			raw_data_dict = {'car_data': copy.deepcopy(car_data_raw),
							'rsu_data': copy.deepcopy(rsu_data_raw)}
			self.pre_raw_data_bank.update({step: raw_data_dict})
			latency_step = self.config['simulation']['comm_latency']
			use_delayed_data = True  # 默认尝试使用延迟数据
			if random.random() < packet_loss_rate:
				use_delayed_data = False  # 触发丢包
				# print(f'[Packet Loss] 丢包 at step={step}')
			sorted_keys = sorted(list(self.pre_raw_data_bank.keys()))
			if step > latency_step:
				if step-sorted_keys[0] > latency_step:
					self.pre_raw_data_bank.pop(sorted_keys[0])
				if step-latency_step in self.pre_raw_data_bank and use_delayed_data:
					raw_data_used = self.pre_raw_data_bank[step-latency_step]
					for i in range(len(car_data_raw)):
						if i > 0:
							car_data_raw[i] = raw_data_used['car_data'][i]
					rsu_data_raw = raw_data_used['rsu_data']
				else:
					pass  # 丢包
					for i in range(len(car_data_raw)):
						if i > 0:
							car_data_raw[i]=None
					rsu_data_raw=[]
			### load data for visualization and planning
		car_data, car_mask = self.check_data(car_data_raw)
		rsu_data, _ = self.check_data(rsu_data_raw, car=False)
		try:
			batch_data = self.collate_batch_infer_perception(car_data, rsu_data)  # batch_size: N*(N+M)
		except Exception as e:
			print(f"[WARNING] collate_batch_infer_perception failed: {e}, using previous control")
			# 返回上一帧的控制信号
			control_all = []
			for ego_i in range(self.ego_vehicles_num):
				if ego_i in self.prev_control:
					control_all.append(self.prev_control[ego_i])
				else:
					control = carla.VehicleControl()
					control.throttle = 0.5
					control.brake = 0.0
					control.steer = 0.0
					control_all.append(control)
			return control_all

		### load data for perception
		extra_source = {}
		actors_data = self.collect_actor_data()

		def _attach_current_actors(data_item):
			if data_item is None:
				return None
			data_with_actors = dict(data_item)
			data_with_actors['actors_data'] = copy.deepcopy(actors_data)
			return data_with_actors

		# Do not mutate cached delayed samples: they must stay frozen at their original frame.
		extra_source['car_data'] = [_attach_current_actors(data) for data in car_data_raw]
		extra_source['rsu_data'] = [_attach_current_actors(data) for data in rsu_data_raw]
		data = self.perception_dataloader.__getitem__(idx=None, extra_source=extra_source)
		batch_data_perception = [data]
		batch_data_perception = self.perception_dataloader.collate_batch_test(batch_data_perception, online_eval_only=False)
		batch_data_perception = train_utils.to_device(batch_data_perception, self.device)
		
		# infer_result = inference_utils.inference_intermediate_fusion_multiclass(batch_data_perception,
		# 												self.perception_model,
		# 												self.perception_dataloader,
		# 												online_eval_only=False)

		############## end2end output ###########################
		output_dict = OrderedDict()
		for cav_id, cav_content in batch_data_perception.items():
			output_dict[cav_id] = self.perception_model(cav_content)

		# Debug: 打印 CAV 每个类别的最高置信度（sigmoid 后）
		try:
			import torch.nn.functional as _F
			_cls_names = ['vehicle', 'pedestrian', 'bicycle']
			for _cid, _cov in output_dict.items():
				if _cid != 'ego' and 'cls_preds' in _cov:
					_cls_raw = _cov['cls_preds']
					_cls_sig = _F.sigmoid(_cls_raw)
					for _ci in range(min(_cls_sig.shape[1], 3)):
						_max_s = _cls_sig[0, _ci].max().item()
						# print(f"[CAV-DEBUG] {_cid} class={_cls_names[_ci]} max_score={_max_s:.4f}", flush=True)
		except Exception as _dbg_e:
			print(f"[CAV-DEBUG] error: {_dbg_e}", flush=True)

		# ====== 分别获取 ego-only 和 CAV-only 的检测结果 ======
		ego_only_result = None
		ego_box_count = 0
		cav_results = []  # 初始化，避免后续引用时未定义

		# 检查是否有 GT 数据可用（在线推理时 GT 可能为 None）
		has_gt_data = (
			batch_data_perception['ego'].get('object_bbx_center') is not None
			and batch_data_perception['ego'].get('gt_object_bbx_center') is not None
		)

		# Debug: print shapes of model output BEFORE post_process
		# try:
		# 	import sys as _sys
		# 	for k, v in output_dict.get('ego', {}).items():
		# 		if isinstance(v, torch.Tensor):
		# 			print(f"[DEBUG] output_dict['ego']['{k}'] shape: {v.shape}", file=_sys.stderr, flush=True)
		# except Exception as de:
		# 	print(f"[DEBUG] output_dict keys: {list(output_dict.keys())}", flush=True)
		# 	import traceback as _tb; _tb.print_exc()

		if has_gt_data:
			try:
				ego_pred_box, ego_pred_score, ego_gt_box = \
					self.perception_dataloader.post_process_multiclass_no_fusion(
						batch_data_perception, output_dict, online_eval_only=True)
				# 获取ego位置信息用于可视化
				ego_meas = batch_data_perception['ego'].get('measurements', None)
				if ego_meas is not None:
					ego_only_result = {
						"pred_box_tensor": ego_pred_box,
						"pred_score": ego_pred_score,
						"gt_box_tensor": ego_gt_box,
						"ego_yaw": ego_meas.get('theta', 0) + np.pi,
						"ego_position": np.array([ego_meas.get('lidar_pose_x', 0), ego_meas.get('lidar_pose_y', 0)]),
							"agent_label": "ego"
					}
				else:
					ego_only_result = {"pred_box_tensor": ego_pred_box,
								   "pred_score": ego_pred_score,
								   "gt_box_tensor": ego_gt_box,
								   "agent_label": "ego"}
				ego_box_count = 0
				if isinstance(ego_pred_box, torch.Tensor):
					ego_box_count = ego_pred_box.shape[0]
				elif isinstance(ego_pred_box, list):
					for cls_boxes in ego_pred_box:
						if cls_boxes is not None:
							ego_box_count += cls_boxes.shape[0] if hasattr(cls_boxes, 'shape') else len(cls_boxes)
			except Exception as e:
				pass
		else:
			# 没有 GT 数据时，使用不需要 GT 的单智能体后处理
			try:
				ego_pred_box, ego_pred_score, ego_gt_box = \
					self.perception_dataloader.post_process_multiclass_single_no_gt(output_dict, batch_data_perception)
				# 获取ego位置信息用于可视化
				ego_meas = batch_data_perception['ego'].get('measurements', None)
				if ego_meas is not None:
					ego_only_result = {
						"pred_box_tensor": ego_pred_box,
						"pred_score": ego_pred_score,
						"gt_box_tensor": ego_gt_box,
						"ego_yaw": ego_meas.get('theta', 0) + np.pi,
						"ego_position": np.array([ego_meas.get('lidar_pose_x', 0), ego_meas.get('lidar_pose_y', 0)]),
						"agent_label": "ego"
					}
				else:
					ego_only_result = {"pred_box_tensor": ego_pred_box,
								   "pred_score": ego_pred_score,
								   "gt_box_tensor": ego_gt_box,
								   "agent_label": "ego"}
				ego_box_count = 0
				if isinstance(ego_pred_box, torch.Tensor):
					ego_box_count = ego_pred_box.shape[0]
				elif isinstance(ego_pred_box, list):
					for cls_boxes in ego_pred_box:
						if cls_boxes is not None:
							ego_box_count += cls_boxes.shape[0] if hasattr(cls_boxes, 'shape') else len(cls_boxes)
			except Exception as e:
				pass
		cav_has_gt_data = False
		cav_ids = [k for k in output_dict.keys() if k != 'ego']
		if len(cav_ids) > 0 and has_gt_data:
			first_cav = cav_ids[0]
			cav_data_check = batch_data_perception.get(first_cav, {})
			if cav_data_check.get('object_bbx_center') is not None and cav_data_check.get('gt_object_bbx_center') is not None:
				cav_has_gt_data = True

		if cav_has_gt_data:
			try:
				cav_results = []  # 处理所有 CAV，不只第一个
				for _cav_id in cav_ids:
					cav_data_dict = OrderedDict()
					cav_output_dict = OrderedDict()
					cav_data_dict['ego'] = batch_data_perception[_cav_id]
					# CAV-only: 临时替换 transformation_matrix 为单位矩阵，使检测框留在 CAV 自身坐标系
					_orig_tm = cav_data_dict['ego']['transformation_matrix']
					_orig_tm_clean = cav_data_dict['ego']['transformation_matrix_clean']
					cav_data_dict['ego']['transformation_matrix'] = torch.eye(4).cuda()
					cav_data_dict['ego']['transformation_matrix_clean'] = torch.eye(4).cuda()
					cav_output_dict['ego'] = output_dict[_cav_id]
					cav_pred_box, cav_pred_score, cav_gt_box = \
						self.perception_dataloader.post_process_multiclass_no_fusion(
							cav_data_dict, cav_output_dict, online_eval_only=True)
					# 恢复原始 transformation_matrix，避免影响后续融合后处理
					cav_data_dict['ego']['transformation_matrix'] = _orig_tm
					cav_data_dict['ego']['transformation_matrix_clean'] = _orig_tm_clean

					# 获取CAV的位置信息用于可视化
					cav_measurements = batch_data_perception[_cav_id].get('measurements', None)
					if cav_measurements is not None:
						cav_theta = cav_measurements.get('theta', 0)
						cav_lidar_pose_x = cav_measurements.get('lidar_pose_x', 0)
						cav_lidar_pose_y = cav_measurements.get('lidar_pose_y', 0)
						cav_only_result = {
							"pred_box_tensor": cav_pred_box,
							"pred_score": cav_pred_score,
							"gt_box_tensor": cav_gt_box,
							"ego_yaw": cav_theta + np.pi,  # 转换为可视化坐标系
							"ego_position": np.array([cav_lidar_pose_x, cav_lidar_pose_y]),
							"agent_label": "cav"
						}
					else:
						cav_only_result = {"pred_box_tensor": cav_pred_box,
									   "pred_score": cav_pred_score,
									   "gt_box_tensor": cav_gt_box,
									   "agent_label": "cav"}
					cav_results.append((_cav_id, cav_only_result))
			except Exception as e:
				print(f"[CAV-GT-WARN] post_process_multiclass_no_fusion failed: {e}, falling back to no-GT path", flush=True)
				# 关键：恢复 try 块中被修改的 transformation_matrix！
				# 因为异常可能发生在循环中间，_cav_id 指向当前处理的 CAV
				try:
					if '_orig_tm' in dir() and '_orig_tm_clean' in dir() and '_cav_id' in dir():
						batch_data_perception[_cav_id]['transformation_matrix'] = _orig_tm
						batch_data_perception[_cav_id]['transformation_matrix_clean'] = _orig_tm_clean
				except:
					pass
				# GT 数据格式不兼容，fallback 到无 GT 路径（与 elif 分支完全一致）
				cav_results = []
				try:
					for cav_idx, cav_id in enumerate(cav_ids):
						cav_output_dict = OrderedDict()
						cav_output_dict['ego'] = output_dict[cav_id]

						# 获取 CAV 的 data_dict（包含 transformation_matrix 和 anchor_box）
						cav_data_dict_fb = OrderedDict()
						cav_data_dict_fb['ego'] = batch_data_perception[cav_id]
						# 临时替换 transformation_matrix 为单位矩阵
						_orig_tm_fb = cav_data_dict_fb['ego']['transformation_matrix']
						_orig_tm_clean_fb = cav_data_dict_fb['ego']['transformation_matrix_clean']
						cav_data_dict_fb['ego']['transformation_matrix'] = torch.eye(4).cuda()
						cav_data_dict_fb['ego']['transformation_matrix_clean'] = torch.eye(4).cuda()

						cav_pred_box, cav_pred_score, cav_gt_box = \
							self.perception_dataloader.post_process_multiclass_single_no_gt(
								cav_output_dict, cav_data_dict_fb)
						# 恢复原始 transformation_matrix
						cav_data_dict_fb['ego']['transformation_matrix'] = _orig_tm_fb
						cav_data_dict_fb['ego']['transformation_matrix_clean'] = _orig_tm_clean_fb

						cav_measurements = batch_data_perception[cav_id].get('measurements', None)
						if cav_measurements is not None:
							cav_theta = cav_measurements.get('theta', 0)
							cav_lidar_pose_x = cav_measurements.get('lidar_pose_x', 0)
							cav_lidar_pose_y = cav_measurements.get('lidar_pose_y', 0)
							cav_only_result = {
								"pred_box_tensor": cav_pred_box,
								"pred_score": cav_pred_score,
								"gt_box_tensor": cav_gt_box,
								"ego_yaw": cav_theta + np.pi,
								"ego_position": np.array([cav_lidar_pose_x, cav_lidar_pose_y]),
								"agent_label": "cav"
							}
						else:
							cav_only_result = {"pred_box_tensor": cav_pred_box,
										   "pred_score": cav_pred_score,
									   "gt_box_tensor": cav_gt_box,
									   "agent_label": "cav"}
						cav_results.append((cav_id, cav_only_result))
				except Exception as e2:
					print(f"[CAV-GT-WARN] no-GT fallback also failed: {e2}", flush=True)
					cav_results = []
		elif len(cav_ids) > 0:
			# 没有 GT 数据但有 CAV，尝试使用无 GT 的单智能体后处理
			# 为每个CAV分别处理并保存图像
			cav_results = []  # 存储每个CAV的结果
			try:
				for cav_idx, cav_id in enumerate(cav_ids):
					cav_output_dict = OrderedDict()
					cav_output_dict['ego'] = output_dict[cav_id]

					# 获取 CAV 的 data_dict（包含 transformation_matrix）
					cav_data_dict = OrderedDict()
					cav_data_dict['ego'] = batch_data_perception[cav_id]
					# CAV-only: 临时替换 transformation_matrix 为单位矩阵，使检测框留在 CAV 自身坐标系
					_orig_tm = cav_data_dict['ego']['transformation_matrix']
					_orig_tm_clean = cav_data_dict['ego']['transformation_matrix_clean']
					cav_data_dict['ego']['transformation_matrix'] = torch.eye(4).cuda()
					cav_data_dict['ego']['transformation_matrix_clean'] = torch.eye(4).cuda()

					cav_pred_box, cav_pred_score, cav_gt_box = \
						self.perception_dataloader.post_process_multiclass_single_no_gt(cav_output_dict, cav_data_dict)
					# 恢复原始 transformation_matrix，避免影响后续融合后处理
					cav_data_dict['ego']['transformation_matrix'] = _orig_tm
					cav_data_dict['ego']['transformation_matrix_clean'] = _orig_tm_clean

					# 获取 CAV 的位置信息用于可视化
					cav_measurements = batch_data_perception[cav_id].get('measurements', None)
					if cav_measurements is not None:
						cav_theta = cav_measurements.get('theta', 0)
						cav_lidar_pose_x = cav_measurements.get('lidar_pose_x', 0)
						cav_lidar_pose_y = cav_measurements.get('lidar_pose_y', 0)
						cav_result = {
							"pred_box_tensor": cav_pred_box,
							"pred_score": cav_pred_score,
							"gt_box_tensor": cav_gt_box,
							"ego_yaw": cav_theta + np.pi,  # 转换为可视化坐标系
							"ego_position": np.array([cav_lidar_pose_x, cav_lidar_pose_y]),
							"agent_label": "cav"
						}
					else:
						cav_result = {"pred_box_tensor": cav_pred_box,
									   "pred_score": cav_pred_score,
									   "gt_box_tensor": cav_gt_box,
									   "agent_label": "cav"}
					cav_results.append((cav_id, cav_result))
			except Exception as e:
				pass
		else:
			pass
		# =========================================================

		# print("here")
		# print(self.online_eval_only)
		pred_box_tensor, pred_score, gt_box_tensor = \
			self.perception_dataloader.post_process_multiclass(batch_data_perception,
								output_dict, online_eval_only=False)
		infer_result = {"pred_box_tensor" : pred_box_tensor, \
						"pred_score" : pred_score, \
						"gt_box_tensor" : gt_box_tensor}
		if "comm_rate" in output_dict['ego']:
			infer_result.update({"comm_rate" : output_dict['ego']['comm_rate']})

		# ego_box_count 已在上方 ego-only 后处理中计算，直接用于可视化颜色区分
		ego_pred_box_count = ego_box_count

		def _as_numpy_matrix(_mat):
			if isinstance(_mat, torch.Tensor):
				return _mat.detach().cpu().numpy()
			return np.array(_mat)

		def _as_torch_matrix(_mat, _device):
			if isinstance(_mat, torch.Tensor):
				return _mat.to(_device).float()
			return torch.from_numpy(np.array(_mat)).to(_device).float()

		def _measurement_to_opencood_pose(_meas):
			return [
				float(_meas['lidar_pose_x']),
				float(_meas['lidar_pose_y']),
				0.0,
				0.0,
				float(_meas['theta']) / np.pi * 180.0 - 90.0,
				0.0
			]

		def _get_cav_to_clean_ego_matrix(_cav_id, _device):
			"""
			Use delayed/noisy CAV pose as source, but current clean ego pose as target.
			This preserves CAV latency/localization error instead of letting noisy ego pose
			cancel part of the offset when projecting CAV boxes into ego coordinates.
			使用本地 3-DOF x_to_world ([x, y, roll] 弧度)，而非 6-DOF 版本。
			"""
			_base_tm = batch_data_perception[_cav_id]['transformation_matrix']
			try:
				_base_np = _as_numpy_matrix(_base_tm)
				_ego_lidar_pose = batch_data_perception['ego'].get('lidar_pose', None)
				if _ego_lidar_pose is None:
					return _as_torch_matrix(_base_tm, _device)
				if isinstance(_ego_lidar_pose, torch.Tensor):
					_ego_noisy_pose = _ego_lidar_pose[0].detach().cpu().numpy()
				else:
					_ego_noisy_pose = np.array(_ego_lidar_pose[0])
				# _ego_noisy_pose: 来自 lidar_pose，格式 [-y, x, θ+π] 弧度
				# ego_clean: 必须用相同格式，否则 x_to_world 矩阵不一致
				_ego_meas = car_data_raw[0]['measurements']
				_ego_clean_pose_3dof = [
					-float(_ego_meas['lidar_pose_y']),
					float(_ego_meas['lidar_pose_x']),
					float(_ego_meas['theta']) + np.pi
				]
				# 使用本地 3-DOF x_to_world (格式 [-y, x, θ+π]，与 lidar_pose 一致)
				_target_correction = np.linalg.solve(
					x_to_world(_ego_clean_pose_3dof),
					x_to_world(_ego_noisy_pose)
				)
				_corrected_tm = np.dot(_target_correction, _base_np)
				return torch.from_numpy(_corrected_tm).to(_device).float()
			except Exception as _tm_err:
				print(f"[CAV-TM-WARN] use original transform for {_cav_id}: {_tm_err}", flush=True)
				return _as_torch_matrix(_base_tm, _device)

		def _get_current_ego_lidar_for_vis():
			"""
			Return the current-frame ego lidar in the same local frame as current ego GT.
			Use raw ego sensor data first so CAV-only figures do not inherit delayed/fused
			point clouds from the OpenCOOD batch.
			"""
			_pcd = None
			try:
				if car_data_raw[0] is not None and 'lidar' in car_data_raw[0]:
					_pcd = car_data_raw[0]['lidar'][:, :3].copy()
					_pcd[:, 1] *= -1
			except Exception:
				_pcd = None
			if _pcd is None:
				_pcd = batch_data_perception['ego']['origin_lidar']
				if isinstance(_pcd, torch.Tensor) and _pcd.dim() > 2:
					_pcd = _pcd[0]
				elif isinstance(_pcd, np.ndarray) and _pcd.ndim > 2:
					_pcd = _pcd[0]
			if isinstance(_pcd, np.ndarray):
				_pcd = torch.from_numpy(_pcd).float()
			if isinstance(_pcd, torch.Tensor):
				_pcd = _pcd.cpu().float()
			return _pcd

		# 手动将 CAV-only 的检测框变换到 ego 坐标系并合并到 infer_result 中
		# 原因：late fusion 模型在推理模式下只输出 ego 的单智能体结果，
		# post_process_multiclass 返回的只有 ego 的框，需要手动补充 CAV 的框
		from opencood.utils import box_utils
		# 先将 infer_result 中的 list 格式拼接为 tensor
		if isinstance(infer_result.get('pred_box_tensor'), list):
			valid = [b for b in infer_result['pred_box_tensor'] if b is not None]
			infer_result['pred_box_tensor'] = torch.cat(valid, dim=0) if len(valid) > 0 else None
		if isinstance(infer_result.get('pred_score'), list):
			valid = [s for s in infer_result['pred_score'] if s is not None]
			infer_result['pred_score'] = torch.cat(valid, dim=0) if len(valid) > 0 else None
		for cav_id, cav_result in cav_results:
			cav_pred_box = cav_result.get('pred_box_tensor', None)
			if cav_pred_box is not None:
				# cav_pred_box 是 list 格式（多类），先拼接
				if isinstance(cav_pred_box, list):
					valid_boxes = [b for b in cav_pred_box if b is not None]
					if len(valid_boxes) == 0:
						continue
					cav_pred_box = torch.cat(valid_boxes, dim=0)
				if cav_pred_box.shape[0] == 0:
					continue
				# 获取 CAV 到 clean/current ego 的变换矩阵，保留 CAV 的时延/定位偏移
				cav_tm = _get_cav_to_clean_ego_matrix(cav_id, cav_pred_box.device)
				# 将 CAV 框从 CAV 坐标系变换到 ego 坐标系
				cav_pred_box_ego = box_utils.project_box3d(cav_pred_box, cav_tm)
				# 合并到 infer_result
				if infer_result['pred_box_tensor'] is not None:
					infer_result['pred_box_tensor'] = torch.cat([infer_result['pred_box_tensor'], cav_pred_box_ego], dim=0)
				else:
					infer_result['pred_box_tensor'] = cav_pred_box_ego
				# 合并 score
				cav_score = cav_result.get('pred_score', None)
				if cav_score is not None:
					if isinstance(cav_score, list):
						valid_scores = [s for s in cav_score if s is not None]
						if len(valid_scores) > 0:
							cav_score = torch.cat(valid_scores, dim=0)
						else:
							cav_score = None
				if cav_score is not None and infer_result.get('pred_score') is not None:
					infer_result['pred_score'] = torch.cat([infer_result['pred_score'], cav_score], dim=0)
				elif cav_score is not None:
					infer_result['pred_score'] = cav_score
		############################################################
		attrib_list = ['pred_box_tensor', 'pred_score', 'gt_box_tensor']
		for attrib in attrib_list:
			if isinstance(infer_result[attrib], list):
				infer_result_tensor = []
				for i in range(len(infer_result[attrib])):
					if infer_result[attrib][i] is not None:
						infer_result_tensor.append(infer_result[attrib][i])
				if len(infer_result_tensor)>0:
					infer_result[attrib] = torch.cat(infer_result_tensor, dim=0)
				else:
					infer_result[attrib] = None

			# ====== Ego-CAV IoU 计算 (世界坐标系) ======
			from opencood.utils import box_utils as iou_box_utils
			ego_boxes_tensor = _flatten_pred_boxes(ego_only_result) if ego_only_result is not None else None

			# ego 传感器坐标系 → 世界坐标系的变换参数
			_ego_meas_iou = car_data_raw[0]['measurements']
			_angle_iou = np.pi/2 - _ego_meas_iou['theta']
			_cos_iou, _sin_iou = np.cos(_angle_iou), np.sin(_angle_iou)

			def _boxes_to_world_iou(_bt):
				"""将 ego 传感器坐标系的检测框转到世界坐标系"""
				if _bt is None:
					return None
				_np = _bt.cpu().numpy().copy()
				_ox = _np[:, :4, 0].copy()
				_oy = _np[:, :4, 1].copy()
				_np[:, :4, 0] = _cos_iou * _ox - _sin_iou * _oy + _ego_meas_iou['lidar_pose_y']
				_np[:, :4, 1] = _sin_iou * _ox + _cos_iou * _oy + _ego_meas_iou['lidar_pose_x']
				return torch.from_numpy(_np).to(_bt.device)

			# ego 框 → 世界坐标系
			ego_boxes_world = _boxes_to_world_iou(ego_boxes_tensor)
			# CAV 框 → 先投到 ego 坐标系 → 再转世界坐标系
			cav_iou_results = []
			for cav_idx_iou, (cav_id_iou, cav_result_iou) in enumerate(cav_results):
				cav_boxes_local = _flatten_pred_boxes(cav_result_iou)
				if ego_boxes_world is not None and cav_boxes_local is not None:
					cav_tm = _get_cav_to_clean_ego_matrix(cav_id_iou, cav_boxes_local.device)
					cav_boxes_ego = iou_box_utils.project_box3d(cav_boxes_local, cav_tm)
					cav_boxes_world = _boxes_to_world_iou(cav_boxes_ego)
					# 直接在世界坐标系下计算 IoU
					iou_pairs = calc_bev_iou_matrix(ego_boxes_world, cav_boxes_world)
					if len(iou_pairs) > 0:
						for (ei, ci, iou_val, r_ego, r_cav, overlap_cx, overlap_cy) in iou_pairs:
							cav_iou_results.append({'frame': step, 'cav_id': str(cav_id_iou), 'ego_idx': ei, 'cav_idx': ci,
								'iou': float(iou_val), 'overlap_ratio_ego': float(r_ego), 'overlap_ratio_cav': float(r_cav),
								'overlap_cx': float(overlap_cx), 'overlap_cy': float(overlap_cy)})
		# ====== 输出目录(被 bev_raw / ego_only / cav_only 写盘共用,在 IoU 块外以确保无重叠时也能用) ======
		from opencood.utils import box_utils as _raw_box_utils
		folder_path = None
		bbox_folder_path = None
		if self.save_path is not None:
			folder_path = self.save_path / pathlib.Path("ego_vehicle_{}".format(0))
			if not os.path.exists(folder_path):
				os.mkdir(folder_path)
			bbox_folder_path = os.path.join(folder_path, 'birdview')
			if not os.path.exists(bbox_folder_path):
				os.mkdir(bbox_folder_path)

		# ====== 共享可视化数据(bev_pcd / GT / 图像)初始化(无论有无 IoU 重叠都要用) ======
		bev_detection_image = None
		vis_raw_path = os.path.join(folder_path, 'bev_raw_%05d.png' % step) if folder_path is not None else None

		projected_lidar_stack = batch_data_perception['ego'].get('projected_lidar_stack',
																 batch_data_perception['ego']['origin_lidar'])
		if isinstance(projected_lidar_stack, list):
			try:
				projected_lidar_stack = np.vstack(projected_lidar_stack)
			except:
				projected_lidar_stack = batch_data_perception['ego']['origin_lidar']
		if hasattr(projected_lidar_stack, 'shape') and len(projected_lidar_stack.shape) == 2 and projected_lidar_stack.shape[1] >= 3:
			bev_pcd = projected_lidar_stack
		else:
			bev_pcd = batch_data_perception['ego']['origin_lidar']
		if isinstance(bev_pcd, np.ndarray):
			bev_pcd = torch.from_numpy(bev_pcd).float()
		if isinstance(bev_pcd, torch.Tensor):
			bev_pcd = bev_pcd.cpu().float()

		raw_gt_for_vis = ego_only_result.get('gt_box_tensor', None) if ego_only_result is not None else None
		if raw_gt_for_vis is None:
			raw_gt_for_vis = infer_result.get('gt_box_tensor', None)
		raw_gt_for_match = raw_gt_for_vis
		if isinstance(raw_gt_for_match, list):
			_valid_gt = [g for g in raw_gt_for_match if g is not None]
			raw_gt_for_match = torch.cat(_valid_gt, dim=0) if len(_valid_gt) > 0 else None

			# ====== 跨 Agent IoU 邻接矩阵 → iou_matrix_log.csv (世界坐标系) ======
			try:
				# 复用 IoU 计算时已定义的世界坐标转换函数（如果上面没定义则在此定义）
				if '_boxes_to_world_iou' not in dir():
					_ego_meas_w = car_data_raw[0]['measurements']
					_angle_w = np.pi/2 - _ego_meas_w['theta']
					_cos_w, _sin_w = np.cos(_angle_w), np.sin(_angle_w)
					def _boxes_to_world_iou(_bt):
						if _bt is None:
							return None
						_np = _bt.cpu().numpy().copy()
						_ox = _np[:, :4, 0].copy()
						_oy = _np[:, :4, 1].copy()
						_np[:, :4, 0] = _cos_w * _ox - _sin_w * _oy + _ego_meas_w['lidar_pose_y']
						_np[:, :4, 1] = _sin_w * _ox + _cos_w * _oy + _ego_meas_w['lidar_pose_x']
						return torch.from_numpy(_np).to(_bt.device)

				from opencood.utils import box_utils as _iou_bu
				all_agents = []
				all_boxes = []
				# ego 的框 → 世界坐标系
				if ego_boxes_tensor is not None:
					all_agents.append("ego")
					all_boxes.append(_boxes_to_world_iou(ego_boxes_tensor))
				# CAV 的框 → 先投影到 ego 坐标系 → 再转世界坐标系（修复：移出 if 块）
				for _cav_idx_m, (_cav_id_m, _cav_result_m) in enumerate(cav_results):
					_cav_boxes_local_m = _flatten_pred_boxes(_cav_result_m)
					if _cav_boxes_local_m is not None:
						_cav_tm_m = _get_cav_to_clean_ego_matrix(_cav_id_m, _cav_boxes_local_m.device)
						_cav_boxes_ego_m = _iou_bu.project_box3d(_cav_boxes_local_m, _cav_tm_m)
						all_agents.append(str(_cav_id_m))
						all_boxes.append(_boxes_to_world_iou(_cav_boxes_ego_m))

				_N = len(all_agents)
				if _N >= 2:
					_matrix = [[0.0]*_N for _ in range(_N)]
					for _i in range(_N):
						for _j in range(_i, _N):
							if _i == _j:
								_matrix[_i][_j] = 1.0 if all_boxes[_i] is not None else 0.0
							else:
								_pairs = calc_bev_iou_matrix(all_boxes[_i], all_boxes[_j])
								if _pairs:
									_avg_iou = sum(p[2] for p in _pairs) / len(_pairs)
								else:
									_avg_iou = 0.0
								_matrix[_i][_j] = _matrix[_j][_i] = round(_avg_iou, 6)
					# 写入 CSV
					import csv as _csv
					import json as _json
					if self.save_path is None:
						raise RuntimeError("save_path is None, cannot write iou_matrix_log.csv")
					iou_matrix_path = os.path.join(str(self.save_path / pathlib.Path("ego_vehicle_{}".format(0))), 'iou_matrix_log.csv')
					write_header_m = not os.path.exists(iou_matrix_path)
					with open(iou_matrix_path, 'a', newline='') as f_m:
						writer_m = _csv.DictWriter(f_m, fieldnames=['frame', 'agent_names', 'matrix_json'])
						if write_header_m:
							writer_m.writeheader()
						writer_m.writerow({
							'frame': step,
							'agent_names': _json.dumps(all_agents),
							'matrix_json': _json.dumps(_matrix)
						})
			except Exception as _iou_m_err:
				print(f"[IOU-MATRIX] error: {_iou_m_err}", flush=True)

			# ====== 检测框世界坐标 → detection_boxes_world.csv ======
			try:
				import csv as _db_csv
				# 复用 _boxes_to_world_iou (上面 IoU 计算时已定义)
				_ego_pose_csv = car_data_raw[0]['measurements']
				_db_gt = raw_gt_for_match
				_db_gt_centers = None
				if _db_gt is not None:
					_gt_np_db = _db_gt.cpu().numpy()
					_db_gt_centers = np.zeros((_gt_np_db.shape[0], 2))
					for _gi_db in range(_gt_np_db.shape[0]):
						_db_gt_centers[_gi_db, 0] = _gt_np_db[_gi_db, :4, 0].mean()
						_db_gt_centers[_gi_db, 1] = _gt_np_db[_gi_db, :4, 1].mean()

				def _calc_box_props(corners_2d):
					"""从世界坐标4角点计算 center, width, length, yaw"""
					cx = float(corners_2d[:, 0].mean())
					cy = float(corners_2d[:, 1].mean())
					# 相邻角点距离 → width, length
					d01 = np.linalg.norm(corners_2d[1] - corners_2d[0])
					d12 = np.linalg.norm(corners_2d[2] - corners_2d[1])
					w = float(min(d01, d12))
					l = float(max(d01, d12))
					# 朝向：长边方向
					if d01 >= d12:
						edge = corners_2d[1] - corners_2d[0]
					else:
						edge = corners_2d[2] - corners_2d[1]
					yaw = float(np.arctan2(edge[1], edge[0]))
					return cx, cy, w, l, yaw

				_db_rows = []
				# ego 框
				if ego_boxes_tensor is not None:
					_ego_world = _boxes_to_world_iou(ego_boxes_tensor)
					if _ego_world is not None:
						_ew_np = _ego_world.cpu().numpy()
						for _bi in range(_ew_np.shape[0]):
							_c = _ew_np[_bi, :4, :2]  # (4, 2)
							cx, cy, w, l, yaw = _calc_box_props(_c)
							gt_id = -1
							if _db_gt_centers is not None:
								_dists_db = np.sqrt((_db_gt_centers[:, 0] - cx)**2 + (_db_gt_centers[:, 1] - cy)**2)
								_near_db = np.argmin(_dists_db)
								if _dists_db[_near_db] < 3.0:
									gt_id = int(_near_db)
							_db_rows.append({
								'frame': step, 'agent': 'ego', 'det_idx': _bi,
								'c1_x': round(_c[0,0], 4), 'c1_y': round(_c[0,1], 4),
								'c2_x': round(_c[1,0], 4), 'c2_y': round(_c[1,1], 4),
								'c3_x': round(_c[2,0], 4), 'c3_y': round(_c[2,1], 4),
								'c4_x': round(_c[3,0], 4), 'c4_y': round(_c[3,1], 4),
								'center_x': round(cx, 4), 'center_y': round(cy, 4),
								'width': round(w, 4), 'length': round(l, 4), 'yaw': round(yaw, 6),
								'gt_id': gt_id,
								'ego_x': round(float(_ego_pose_csv['lidar_pose_x']), 4),
								'ego_y': round(float(_ego_pose_csv['lidar_pose_y']), 4),
								'ego_theta': round(float(_ego_pose_csv['theta']), 6)
							})
				# CAV 框
				for _cav_idx_db, (_cav_id_db, _cav_res_db) in enumerate(cav_results):
					_cav_local_db = _flatten_pred_boxes(_cav_res_db)
					if _cav_local_db is not None:
						from opencood.utils import box_utils as _db_bu
						_cav_tm_db = _get_cav_to_clean_ego_matrix(_cav_id_db, _cav_local_db.device)
						_cav_ego_db = _db_bu.project_box3d(_cav_local_db, _cav_tm_db)
						_cav_world_db = _boxes_to_world_iou(_cav_ego_db)
						if _cav_world_db is not None:
							_cw_np = _cav_world_db.cpu().numpy()
							for _bi_c in range(_cw_np.shape[0]):
								_c = _cw_np[_bi_c, :4, :2]
								cx, cy, w, l, yaw = _calc_box_props(_c)
								gt_id = -1
								if _db_gt_centers is not None:
									_dists_db = np.sqrt((_db_gt_centers[:, 0] - cx)**2 + (_db_gt_centers[:, 1] - cy)**2)
									_near_db = np.argmin(_dists_db)
									if _dists_db[_near_db] < 3.0:
										gt_id = int(_near_db)
								_db_rows.append({
									'frame': step, 'agent': f'cav_{_cav_idx_db}', 'det_idx': _bi_c,
									'c1_x': round(_c[0,0], 4), 'c1_y': round(_c[0,1], 4),
									'c2_x': round(_c[1,0], 4), 'c2_y': round(_c[1,1], 4),
									'c3_x': round(_c[2,0], 4), 'c3_y': round(_c[2,1], 4),
									'c4_x': round(_c[3,0], 4), 'c4_y': round(_c[3,1], 4),
									'center_x': round(cx, 4), 'center_y': round(cy, 4),
									'width': round(w, 4), 'length': round(l, 4), 'yaw': round(yaw, 6),
									'gt_id': gt_id,
									'ego_x': round(float(_ego_pose_csv['lidar_pose_x']), 4),
									'ego_y': round(float(_ego_pose_csv['lidar_pose_y']), 4),
									'ego_theta': round(float(_ego_pose_csv['theta']), 6)
								})

				if len(_db_rows) > 0 and self.save_path is not None:
					_db_path = os.path.join(str(self.save_path / pathlib.Path("ego_vehicle_{}".format(0))), 'detection_boxes_world.csv')
					_db_fields = ['frame', 'agent', 'det_idx',
						'c1_x', 'c1_y', 'c2_x', 'c2_y', 'c3_x', 'c3_y', 'c4_x', 'c4_y',
						'center_x', 'center_y', 'width', 'length', 'yaw', 'gt_id',
						'ego_x', 'ego_y', 'ego_theta']
					_db_write_header = not os.path.exists(_db_path)
					with open(_db_path, 'a', newline='') as _db_f:
						_db_writer = _db_csv.DictWriter(_db_f, fieldnames=_db_fields)
						if _db_write_header:
							_db_writer.writeheader()
						for _db_row in _db_rows:
							_db_writer.writerow(_db_row)
			except Exception as _db_err:
				print(f"[DET-BOXES-CSV] error: {_db_err}", flush=True)
			raw_all_boxes = []
			raw_ego_boxes = _flatten_pred_boxes(ego_only_result) if ego_only_result is not None else None
			raw_ego_count = 0
			if raw_ego_boxes is not None:
				raw_all_boxes.append(raw_ego_boxes)
				raw_ego_count = raw_ego_boxes.shape[0]

			for _cav_id_raw, _cav_res_raw in cav_results:
				_cav_boxes_local = _flatten_pred_boxes(_cav_res_raw)
				if _cav_boxes_local is not None and _cav_boxes_local.shape[0] > 0:
					_cav_tm = _get_cav_to_clean_ego_matrix(_cav_id_raw, _cav_boxes_local.device)
					_cav_boxes_ego = _raw_box_utils.project_box3d(_cav_boxes_local, _cav_tm)
					raw_all_boxes.append(_cav_boxes_ego)

			if len(raw_all_boxes) > 0:
				raw_boxes_tensor = torch.cat(raw_all_boxes, dim=0)
				raw_total = raw_boxes_tensor.shape[0]
				_raw_agent_labels = [""] * raw_total
				_gt_raw = raw_gt_for_match
				if _gt_raw is not None:
					_gt_np = _gt_raw.cpu().numpy()
					_gt_c = np.zeros((_gt_np.shape[0], 2))
					for _gi in range(_gt_np.shape[0]):
						_gt_c[_gi, 0] = _gt_np[_gi, :4, 0].mean()
						_gt_c[_gi, 1] = _gt_np[_gi, :4, 1].mean()
					_raw_np = raw_boxes_tensor.cpu().numpy()
					for _idx in range(raw_total):
						_cx = _raw_np[_idx, :4, 0].mean()
						_cy = _raw_np[_idx, :4, 1].mean()
						_dists = np.sqrt((_gt_c[:, 0] - _cx)**2 + (_gt_c[:, 1] - _cy)**2)
						_near = np.argmin(_dists)
						if _dists[_near] < 3.0:
							_src = "ego" if _idx < raw_ego_count else "cav"
							_raw_agent_labels[_idx] = "GT:" + str(_near) + "(" + _src + ")"
						else:
							_raw_agent_labels[_idx] = str(_idx)
				else:
					_raw_agent_labels = [("ego" if _idx < raw_ego_count else "cav") for _idx in range(raw_total)]
				raw_result = {
					'pred_box_tensor': raw_boxes_tensor,
					'gt_box_tensor': raw_gt_for_vis,
					'agent_label': _raw_agent_labels
				}
				raw_color = np.zeros((raw_total, 3), dtype=np.uint8)
				raw_color[:raw_ego_count] = [255, 0, 0]
				raw_color[raw_ego_count:] = [0, 255, 255]
			else:
				raw_result = {
					'pred_box_tensor': None,
					'gt_box_tensor': raw_gt_for_vis
				}
				raw_color = None

			simple_vis_multiclass.visualize(raw_result,
				bev_pcd,
				self.config['perception']['perception_hypes']['postprocess']['gt_range'],
				vis_raw_path,
				method='bev',
				left_hand=True,
				pred_color=raw_color)

			# ====== DEBUG: 坐标系基准一致性核查 (step>=latency_step 才有意义) ======
			try:
				_dbg = getattr(self.config.get('simulation', {}), 'get', lambda *_: None)('comm_latency', None)
				if _dbg is None:
					_dbg = self.config['simulation'].get('comm_latency', None)
				if step >= int(_dbg or 0) and (step % 4 == 0):
					# 1) current frame clean ego pose (用于 CAV 框 + GT 框的 anchor)
					_ego_clean = _measurement_to_opencood_pose(car_data_raw[0]['measurements'])
					# 2) current frame noisy ego pose (用于点云 + ego 框的 anchor)
					_ego_noisy_t = batch_data_perception['ego'].get('lidar_pose', None)
					if isinstance(_ego_noisy_t, torch.Tensor):
						_ego_noisy = _ego_noisy_t[0].detach().cpu().numpy().tolist()
					else:
						_ego_noisy = list(_ego_noisy_t[0]) if _ego_noisy_t is not None else None
					# 3) 第一个 CAV 的延迟/noisy pose (用于点云)
					_cav_pose_dbg = None
					_cav_id_dbg = None
					for _cid_dbg in batch_data_perception.keys():
						if _cid_dbg == 'ego':
							continue
						_cav_id_dbg = _cid_dbg
						_cav_pose_t = batch_data_perception[_cid_dbg].get('lidar_pose', None)
						if isinstance(_cav_pose_t, torch.Tensor):
							_cav_pose_dbg = _cav_pose_t[0].detach().cpu().numpy().tolist()
						elif _cav_pose_t is not None:
							_cav_pose_dbg = list(_cav_pose_t[0])
						break
					# 4) 几个框的"中心"在画图坐标下的位置（粗略比较错位量）
					_ego_box_dbg = _flatten_pred_boxes(ego_only_result)
					_ego_c_dbg = None
					if _ego_box_dbg is not None and _ego_box_dbg.shape[0] > 0:
						_np = _ego_box_dbg[0].cpu().numpy()
						_ego_c_dbg = (float(_np[:4, 0].mean()), float(_np[:4, 1].mean()))
					_gt_c_dbg = None
					if raw_gt_for_match is not None and raw_gt_for_match.shape[0] > 0:
						_np = raw_gt_for_match[0].cpu().numpy()
						_gt_c_dbg = (float(_np[:4, 0].mean()), float(_np[:4, 1].mean()))
					print(
						f"[COORD-DEBUG] step={step}\n"
						f"  ego_clean(used for CAV+GT) : x={_ego_clean[0]:.3f} y={_ego_clean[1]:.3f} theta={_ego_clean[4]:.3f}deg\n"
						f"  ego_noisy(used for pcd+ego box): x={_ego_noisy[0]:.3f} y={_ego_noisy[1]:.3f} theta={_ego_noisy[4]:.3f}deg\n"
						f"  cav[{_cav_id_dbg}] (delayed, used for pcd) : x={_cav_pose_dbg[0]:.3f} y={_cav_pose_dbg[1]:.3f} theta={_cav_pose_dbg[4]:.3f}deg\n"
						f"  ego box center (in canvas) : {_ego_c_dbg}\n"
						f"  GT   box center (in canvas) : {_gt_c_dbg}",
						flush=True)
			except Exception as _dbg_e:
				print(f"[COORD-DEBUG] error: {_dbg_e}", flush=True)
			# ====== /DEBUG ======

			# 在bev_raw上标注IoU分数
			if vis_raw_path is not None and os.path.exists(vis_raw_path):
				try:
					import cv2 as _cv2
					bev_img = _cv2.imread(vis_raw_path)
					if bev_img is not None:
						pc_range = self.config['perception']['perception_hypes']['postprocess']['gt_range']
						pc_range = [int(v) for v in pc_range]
						img_h, img_w = bev_img.shape[:2]
						# 标注IoU分数
						for iou_row in cav_iou_results:
							cx, cy = iou_row['overlap_cx'], iou_row['overlap_cy']
							cy_draw = -cy
							px = int((cx - pc_range[0]) / (pc_range[3] - pc_range[0]) * img_w)
							py = int((cy_draw - pc_range[1]) / (pc_range[4] - pc_range[1]) * img_h)
							px = max(0, min(px, img_w - 1))
							py = max(0, min(py, img_h - 1))
							iou_val = iou_row['iou']
							text = f"IoU:{iou_val:.2f}"
							font = _cv2.FONT_HERSHEY_SIMPLEX
							font_scale = max(0.4, img_w / 3000.0)
							thickness = max(1, int(img_w / 2000.0))
							(text_w, text_h), _ = _cv2.getTextSize(text, font, font_scale, thickness)
							_cv2.rectangle(bev_img, (px, py - text_h - 4), (px + text_w + 4, py + 4), (0, 0, 0), -1)
							_cv2.putText(bev_img, text, (px + 2, py - 2), font, font_scale, (0, 255, 255), thickness, _cv2.LINE_AA)
						_cv2.imwrite(vis_raw_path, bev_img)
				except Exception as e:
					pass
		# 生成只显示第二个pred的图像用于界面显示
		display_idx = 1  # 只显示第二个pred（index=1）
		# 生成Fusion显示图像（显示所有pred，用红/蓝区分ego和CAV）
		fusion_filtered = filter_infer_result_to_single_idx(infer_result, display_idx)
		# 构建逐框颜色：ego框红色，CAV框蓝色
		fusion_pred_color = None
		if fusion_filtered.get('pred_box_tensor') is not None:
			if isinstance(fusion_filtered['pred_box_tensor'], torch.Tensor):
				total_boxes = fusion_filtered['pred_box_tensor'].shape[0]
			elif isinstance(fusion_filtered['pred_box_tensor'], list):
				total_boxes = sum(b.shape[0] for b in fusion_filtered['pred_box_tensor'] if b is not None)
			else:
				total_boxes = 0
			if total_boxes > 0:
				fusion_pred_color = np.zeros((total_boxes, 3), dtype=np.uint8)
				# ego框为红色
				ego_count_in_filtered = min(ego_pred_box_count, total_boxes)
				fusion_pred_color[:ego_count_in_filtered] = [255, 0, 0]
				# CAV框为蓝色
				fusion_pred_color[ego_count_in_filtered:] = [0, 0, 255]
		bev_detection_image = vis_online_visualize(
			fusion_filtered,
			bev_pcd,
			self.config['perception']['perception_hypes']['postprocess']['gt_range'],
			None,  # 不保存文件，只返回图像
			method='bev',
			left_hand=False,
			pred_color=fusion_pred_color)
		if bev_detection_image is not None:
			bev_detection_image = cv2.resize(bev_detection_image, (500, 1100))
		# 收集CAV车辆信息 - 从collect_actor_data()获取真实的CAV朝向
		cav_yaws = []
		cav_positions = []
		
		# 获取所有actor数据（包括CAV车辆）
		actors_data = self.collect_actor_data()
		
		# 从actors_data中提取CAV车辆信息
		# 注意：actors_data包含所有车辆，包括ego和CAV
		# 我们需要识别哪些是CAV车辆（非ego车辆）
		for actor_id, actor_info in actors_data.items():
			# 跳过行人（tpe=1）和自行车（tpe=3）
			if actor_info.get('tpe', 0) != 0:
				continue
				
			# 获取CAV的位置和朝向
			cav_loc = actor_info['loc']  # [x, y, z]
			cav_ori = actor_info['ori']  # [x, y, z] 方向向量
			
			# 计算CAV的yaw角度（从方向向量）
			# 方向向量是车辆的前向向量
			cav_yaw = np.arctan2(cav_ori[1], cav_ori[0])
			
			# 转换为可视化坐标系（如果需要）
			# 注意：Carla坐标系和可视化坐标系可能需要转换
			# 根据您的描述，CAV左转时yaw=-37.5°，这应该是Carla坐标系中的角度
			# 可视化坐标系可能需要调整
			
			# 将角度转换为可视化坐标系（如果需要）
			# 这里假设Carla的yaw直接可用，但可能需要加上π
			visualization_yaw = cav_yaw + np.pi  # 加上π以匹配可视化坐标系
			
			cav_yaws.append(visualization_yaw)
			cav_positions.append([cav_loc[0], cav_loc[1]])
			
			# 调试信息
			# print(f"CAV ID: {actor_id}, Yaw: {np.degrees(cav_yaw):.1f}°, Vis Yaw: {np.degrees(visualization_yaw):.1f}°, Pos: ({cav_loc[0]:.1f}, {cav_loc[1]:.1f})")
		
		# 将CAV信息添加到infer_result中
		if len(cav_yaws) > 0:
			infer_result["cav_yaws"] = np.array(cav_yaws)
			infer_result["cav_positions"] = np.array(cav_positions)
			
			# 调试：打印CAV信息
			# for i, (yaw, pos) in enumerate(zip(cav_yaws, cav_positions)):
			#     print(f"CAV {i}: yaw={np.degrees(yaw):.1f}°, pos=({pos[0]:.1f}, {pos[1]:.1f})")
		
		# 添加ego车辆信息（用于雷达图遮挡方向计算）
		# ego车辆的yaw需要从car_data_raw[0]中获取
		if car_data_raw[0] is not None:
			ego_measurements = car_data_raw[0]['measurements']
			# 获取ego车辆的yaw（Carla坐标系）
			ego_yaw_carla = ego_measurements["theta"]  # 这是Carla坐标系中的yaw
			# 转换为可视化坐标系（加上π）
			ego_yaw_vis = ego_yaw_carla + np.pi
			# 获取ego车辆的位置
			ego_x = ego_measurements["lidar_pose_x"]
			ego_y = ego_measurements["lidar_pose_y"]
			
			infer_result["ego_yaw"] = ego_yaw_vis
			infer_result["ego_position"] = np.array([ego_x, ego_y])
			
			# 调试信息
			# print(f"Ego车辆: yaw_carla={np.degrees(ego_yaw_carla):.1f}°, yaw_vis={np.degrees(ego_yaw_vis):.1f}°, pos=({ego_x:.1f}, {ego_y:.1f})")
		
		# bev_detection_image = vis_online.visualize(copy.deepcopy(infer_result),
		# 					batch_data_perception['ego']['origin_lidar'][0],
		# 					self.config['perception']['perception_hypes']['postprocess']['gt_range'],
		# 					vis_save_path,
		# 					method='bev',
		# 					left_hand=True)

		### GT-based matching: pred boxes -> nearest GT box ID
		cur_pred_gt_ids = []
		if infer_result['pred_box_tensor'] is not None and infer_result.get('gt_box_tensor') is not None:
			pred_centers = torch.mean(infer_result['pred_box_tensor'][:, :4, :2], dim=1).cpu().numpy()
			gt_centers = torch.mean(infer_result['gt_box_tensor'][:, :4, :2], dim=1).cpu().numpy()
			for pc in pred_centers:
				dists = np.linalg.norm(gt_centers - pc[np.newaxis, :], axis=1)
				nearest = np.argmin(dists)
				if dists[nearest] < 3.0:
					cur_pred_gt_ids.append(int(nearest))
				else:
					cur_pred_gt_ids.append(-1)
		else:
			cur_pred_gt_ids = []

		### filte out ego box
		pred_gt_id_list = []
		if not infer_result['pred_box_tensor'] is None:
			if len(infer_result['pred_box_tensor']) > 0:
				tmp = infer_result['pred_box_tensor'][:,:,0].clone()
				infer_result['pred_box_tensor'][:,:,0]=infer_result['pred_box_tensor'][:,:,1]
				infer_result['pred_box_tensor'][:,:,1] = tmp
			measurements = car_data_raw[0]['measurements']
			num_object = infer_result['pred_box_tensor'].shape[0]
			object_list = []
			ego_processed_count = 0  # 记录过滤后保留的ego框数量
			for i in range(num_object):
				transformed_box = transform_2d_points(
						infer_result['pred_box_tensor'][i].cpu().numpy(),
						np.pi/2 - measurements["theta"],
						measurements["lidar_pose_y"],
						measurements["lidar_pose_x"],
						np.pi/2 - measurements["theta"],
						measurements["y"],
						measurements["x"],
					)
				location_box = np.mean(transformed_box[:4,:2], 0)
				if np.linalg.norm(location_box) < 1.4:
					continue
				object_list.append(torch.from_numpy(transformed_box))
				pred_gt_id_list.append(cur_pred_gt_ids[i] if i < len(cur_pred_gt_ids) else -1)
				if i < ego_pred_box_count:
					ego_processed_count += 1
			if len(object_list) > 0:
				processed_pred_box = torch.stack(object_list, dim=0)
			else:
				processed_pred_box = infer_result['pred_box_tensor'][:0]
		else:
			processed_pred_box = [] # infer_result['pred_box_tensor']
			ego_processed_count = 0

		### turn boxes into occupancy map（只保留ego前方通道内的障碍物）
		occ_pred_box = []
		if len(processed_pred_box) > 0:
			for i in range(len(processed_pred_box)):
				box = processed_pred_box[i]
				loc = torch.mean(box[:4, :2], dim=0)
				x_lat, y_fwd = loc[0].item(), loc[1].item()
				# 只把正前方窄通道内的物体画入occ_map（前方-2~30m，横向-2~2m）
				# 旁边车道的物体不影响ego路径规划
				if -2.0 < y_fwd < 12.0 and -2.0 < x_lat < 2.0:
					occ_pred_box.append(box)
		if len(occ_pred_box) > 0:
			occ_pred_box = torch.stack(occ_pred_box, dim=0)
			occ_map = turn_traffic_into_map(occ_pred_box[:,:4,:2].cpu(), self.det_range)
			occ_pixels = (occ_map > 0).sum()
			# print(f"[OCC-MAP] 通道内: {len(occ_pred_box)}/{len(processed_pred_box)}框, 占用像素: {occ_pixels}")
		else:
			occ_map = turn_traffic_into_map([], self.det_range)
			# print(f"[OCC-MAP] 通道内无障碍物, 总检测: {len(processed_pred_box)}框")

		# # N, K, H, W, C=7
		# occ_map = turn_traffic_into_map(pred_traffic, self.det_range)
		occ_map_shape = occ_map.shape
		occ_map = torch.from_numpy(occ_map).cuda().contiguous().view((-1, 1) + occ_map_shape[1:]) 
		# N, 1, H, W
		
		da = []
		for i in range(len(car_data_raw)):
			da.append(torch.from_numpy(car_data_raw[i]['drivable_area']).cuda().float().unsqueeze(0))
		
		## load feature
		perception_results = output_dict['ego']
		fused_feature_2 = perception_results['fused_feature'].permute(0,1,3,2) 
		fused_feature_3 = torch.flip(fused_feature_2, dims=[2])
		feature = fused_feature_3[:,:,:192,:]	

		self.perception_memory_bank.pop(0)
		if len(self.perception_memory_bank)<5:
			for _ in range(5 - len(self.perception_memory_bank)):
				self.perception_memory_bank.append({
					'occ_map': occ_map, # N, 1, H, W
					'drivable_area': torch.stack(da), # N, 1, H, W
					'detmap_pose': batch_data['detmap_pose'][:len(car_data_raw)], # N, 3
					'target': batch_data['target'][:len(car_data_raw)], # N, 2
					'feature': feature, # N, 128, H, W
				})
		
		### Turn the memoried perception output into planning input
		planning_input = self.generate_planning_input() # planning_input['occupancy'] [1, 5, 6, 192, 96] planning_input['target'] [1,2]

		predicted_waypoints = self.planning_model(planning_input) # [1, 10, 2]
		predicted_waypoints = predicted_waypoints['future_waypoints']
		# predicted_waypoints: N, T_f=10, 2


		# 构建每个 CAV 的世界坐标框和 GT ID，用于 tracking_matrix_log
		# 直接从 cav_results 的 CAV 本地框投影到世界坐标系，不依赖 processed_pred_box 偏移量
		self._cav_box_info = None
		try:
			if len(cav_results) > 0:
				from opencood.utils import box_utils as _cav_box_utils
				_ego_meas_cbi = car_data_raw[0]['measurements']
				_angle_cbi = np.pi/2 - _ego_meas_cbi['theta']
				_cos_cbi, _sin_cbi = np.cos(_angle_cbi), np.sin(_angle_cbi)
				# GT 框中心（ego 坐标系），用于 CAV 框的 GT ID 匹配
				_gt_centers_cbi = None
				if infer_result.get('gt_box_tensor') is not None:
					_gt_np_cbi = infer_result['gt_box_tensor'].cpu().numpy()
					_gt_centers_cbi = np.zeros((_gt_np_cbi.shape[0], 2))
					for _gi_cbi in range(_gt_np_cbi.shape[0]):
						_gt_centers_cbi[_gi_cbi, 0] = _gt_np_cbi[_gi_cbi, :4, 0].mean()
						_gt_centers_cbi[_gi_cbi, 1] = _gt_np_cbi[_gi_cbi, :4, 1].mean()
				_dbg_cav_box = bool(int(os.environ.get('PNP_DBG_CAV_BOX', '0')))
				_cav_box_info_list = []
				for _cidx, (_cid, _cres) in enumerate(cav_results):
					_cbox = _cres.get('pred_box_tensor', None)
					if _cbox is None:
						continue
					if isinstance(_cbox, list):
						_valid = [b for b in _cbox if b is not None]
						_cbox = torch.cat(_valid, dim=0) if _valid else None
					if _cbox is None or _cbox.shape[0] == 0:
						continue
					# CAV 本地框 → ego 坐标系 → 世界坐标系
					_cav_tm_cbi = _get_cav_to_clean_ego_matrix(_cid, _cbox.device)
					_cav_boxes_ego = _cav_box_utils.project_box3d(_cbox, _cav_tm_cbi)
					_cav_np = _cav_boxes_ego.cpu().numpy()
					_wcorners = []
					_wgids = []
					for _bi in range(_cav_np.shape[0]):
						_corners = _cav_np[_bi, :4, :2]
						# DEBUG (gated by PNP_DBG_CAV_BOX=1): CAV box orientation in ego sensor coords
						if _dbg_cav_box and step >= 8:
							_ed0s = _corners[1] - _corners[0]
							_ed1s = _corners[2] - _corners[1]
							_es0 = np.linalg.norm(_ed0s)
							_es1 = np.linalg.norm(_ed1s)
							_elong_ang_s = np.degrees(np.arctan2(_ed1s[1], _ed1s[0])) if _es1 > _es0 else np.degrees(np.arctan2(_ed0s[1], _ed0s[0]))
							print(f'[CAV-SENSOR-ORI] frame={step} cav={_cid} box={_bi} sensor_longAng={_elong_ang_s:.1f}deg (side0={_es0:.1f}m side1={_es1:.1f}m)', flush=True)
						_wc = np.zeros_like(_corners)
						_wc[:, 0] = _cos_cbi * _corners[:, 0] - _sin_cbi * _corners[:, 1] + _ego_meas_cbi['lidar_pose_y']
						_wc[:, 1] = _sin_cbi * _corners[:, 0] + _cos_cbi * _corners[:, 1] + _ego_meas_cbi['lidar_pose_x']
						_wcorners.append(_wc)
						# GT ID 匹配：CAV 框（ego 坐标系）→ 最近 GT 框
						_gid = -1
						if _gt_centers_cbi is not None:
							_cx = _corners[:, 0].mean()
							_cy = _corners[:, 1].mean()
							_dists = np.sqrt((_gt_centers_cbi[:, 0] - _cx)**2 + (_gt_centers_cbi[:, 1] - _cy)**2)
							_near = np.argmin(_dists)
							if _dists[_near] < 3.0:
								_gid = int(_near)
						_wgids.append(_gid)
					if _wcorners:
						if _dbg_cav_box:
							# 调试：打印 CAV 世界坐标框中心
							_wc_centers = [f"({c[:,0].mean():.1f},{c[:,1].mean():.1f})" for c in _wcorners]
							print(f"[CAV-BOX-DBG] frame={step} cav={_cid} "
									  f"n_boxes={len(_wcorners)} gids={_wgids} "
									  f"world_centers={_wc_centers} "
									  f"ego(lx,ly,theta)=({_ego_meas_cbi['lidar_pose_x']:.1f},{_ego_meas_cbi['lidar_pose_y']:.1f},{_ego_meas_cbi['theta']:.3f})", flush=True)
							# 调试：打印框尺寸 + 朝向角度
							_box_wsizes = []
							_box_angles = []
							for _wc in _wcorners:
								_side0 = np.linalg.norm(_wc[1] - _wc[0])
								_side1 = np.linalg.norm(_wc[2] - _wc[1])
								_box_wsizes.append(f'{_side0:.1f}x{_side1:.1f}')
								# side0=corner[0]->corner[1], side1=corner[1]->corner[2] 方向角
								_dir0 = _wc[1] - _wc[0]
								_dir1 = _wc[2] - _wc[1]
								_ang0 = np.degrees(np.arctan2(_dir0[1], _dir0[0]))
								_ang1 = np.degrees(np.arctan2(_dir1[1], _dir1[0]))
								_long_ang = _ang1 if _side1 > _side0 else _ang0
								_box_angles.append(f'longAng={_long_ang:.1f}deg (side0={_ang0:.1f} side1={_ang1:.1f})')
							print(f'[CAV-SIZE-DBG] frame={step} cav={_cid} box_sizes={_box_wsizes}', flush=True)
							print(f'[CAV-ORI-DBG] frame={step} cav={_cid} orientations={_box_angles}', flush=True)
						_cav_box_info_list.append((str(_cid), _wcorners, _wgids))
				if _cav_box_info_list:
					self._cav_box_info = _cav_box_info_list
		except Exception as _cbi_err:
			print(f"[CAV-BOX-INFO] error: {_cbi_err}", flush=True)

		### output postprocess to generate the action, list of actions for N agents
		control_all = self.generate_action_from_model_output(bev_detection_image, None, None, predicted_waypoints, car_data_raw, rsu_data_raw, car_data, rsu_data, batch_data, planning_input, car_mask, step, timestamp, processed_pred_box, pred_gt_id_list, ego_processed_count)
		return control_all
	
	def generate_planning_input(self):
		
		occ_final = torch.zeros(self.ego_vehicles_num, 5, 6, 192, 96).cuda().float()
		# N, T, C, H, W

		self_car_map = render_self_car( 
			loc=np.array([0, 0]),
			ori=np.array([0, -1]),
			box=np.array([2.45, 1.0]),
			color=[1, 1, 0], 
			pixels_per_meter=8,
			max_distance=self.max_distance
		)[:, :, 0]
		self_car_map = block_reduce(self_car_map, block_size=(2, 2), func=np.mean)
		self_car_map = np.clip(self_car_map, 0.0, 255.0)
		self_car_map = self_car_map[:48*4, 48*2:48*4]  # H, W
		occ_ego_temp = torch.from_numpy(self_car_map).cuda().float()[None, None, None, :, :].repeat(self.ego_vehicles_num, 5, 1, 1, 1)

		coordinate_map = torch.ones((5, 2, 192, 96))
		for h in range(192):
			coordinate_map[:, 0, h, :] *= h*self.det_range[-1]-self.det_range[0]
		for w in range(96):
			coordinate_map[:, 1, :, w] *= w*self.det_range[-1]-self.det_range[2]
		coordinate_map = coordinate_map.cuda().float()

		occ_to_warp = torch.zeros(self.ego_vehicles_num, 5, 2, 192, 96).cuda().float()
		# B, T, 2, H, W
		occ_to_warp[:, :, 1:2] = occ_ego_temp
		det_map_pose = torch.zeros(self.ego_vehicles_num, 5, 3).cuda().float()

		##################  end2end feature #####################
		feature_dim = self.perception_memory_bank[0]['feature'].shape[1] # 128,256
		feature_to_warp = torch.zeros(self.ego_vehicles_num, 5, feature_dim, 192, 96).cuda().float()

		feature_warped_list = []

		for agent_i in range(self.ego_vehicles_num):
			for t in range(5):
				occ_others = self.perception_memory_bank[t]['occ_map'][agent_i]  # 1, H, W
				occ_to_warp[agent_i, t, 0:1] = occ_others
				feature_to_warp[agent_i , t, :] = self.perception_memory_bank[t]['feature'][agent_i]
				det_map_pose[:, t] = self.perception_memory_bank[t]['detmap_pose'] # N, 3
			
			local_command_map = render_self_car( 
				loc=self.perception_memory_bank[-1]['target'][agent_i].cpu().numpy(),
				ori=np.array([0, 1]),
				box=np.array([1.0, 1.0]),
				color=[1, 1, 0], 
				pixels_per_meter=8,
				max_distance=self.max_distance
			)[:, :, 0]	
			local_command_map = block_reduce(local_command_map, block_size=(2, 2), func=np.mean)
			local_command_map = np.clip(local_command_map, 0.0, 255.0)
			local_command_map = torch.from_numpy(local_command_map[:48*4, 48*2:48*4]).cuda().float()[None, None, :, :].repeat(5, 1, 1, 1)

			da = self.perception_memory_bank[-1]['drivable_area'][agent_i][None, :, :, :].repeat(5, 1, 1, 1) # 5, 1, H, W

			occ_final[agent_i, :, 2:3] = local_command_map
			occ_final[agent_i, :, 3:5] = coordinate_map
			occ_final[agent_i, :, 5:6] = da
		
			feature_warped = warp_image(det_map_pose, feature_to_warp)
			feature_warped_list.append(feature_warped)

		occ_warped = warp_image(det_map_pose, occ_to_warp)
		occ_final[:, :, :2] = occ_warped

		return {
			"occupancy": occ_final, # N, T=5, C=6, H=192, W=96
			"target": self.perception_memory_bank[-1]['target'],  # N, 2
			"feature_warpped_list": feature_warped_list,
		}

	def generate_action_from_model_output(self, bev_detection_image, ego_only_image, cav0_only_image, pred_waypoints_total, car_data_raw, rsu_data_raw, car_data, rsu_data, batch_data, planning_input, car_mask, step, timestamp, processed_pred_box, pred_gt_id_list=None, ego_processed_count=0):
		# 开发调试打印开关（默认关闭，需要时设置环境变量 PNP_DBG=1）
		_dbg = bool(int(os.environ.get('PNP_DBG', '0')))
		_dbg_step = _dbg and step >= 8
		control_all = []
		tick_data = []

		# 预计算当前帧检测框的世界坐标（用于跨帧速度估计）
		cur_boxes_world = []
		cur_boxes_world_corners = []  # 四角世界坐标，用于跨帧IoU
		if len(processed_pred_box) > 0:
			ego_meas = car_data_raw[0]['measurements']
			angle = np.pi/2 - ego_meas['theta']
			cos_a, sin_a = np.cos(angle), np.sin(angle)
			for i in range(len(processed_pred_box)):
				box = processed_pred_box[i]
				center = torch.mean(box[:4, :2], dim=0).numpy()
				wx = cos_a * center[0] - sin_a * center[1] + ego_meas['y']
				wy = sin_a * center[0] + cos_a * center[1] + ego_meas['x']
				cur_boxes_world.append(np.array([wx, wy]))
				# 四角转到世界坐标
				corners = box[:4, :2].cpu().numpy()  # (4, 2)
				world_corners = np.zeros_like(corners)
				world_corners[:, 0] = cos_a * corners[:, 0] - sin_a * corners[:, 1] + ego_meas['y']
				world_corners[:, 1] = sin_a * corners[:, 0] + cos_a * corners[:, 1] + ego_meas['x']
				cur_boxes_world_corners.append(world_corners)

		ego_i = -1
		for count_i in range(self.ego_vehicles_num):
			if not car_mask[count_i]:
				control_all.append(None)
				tick_data.append(None)
				continue

			# store the data for visualization
			tick_data.append({})
			ego_i += 1
			# get the data for current vehicle
			pred_waypoints = np.around(pred_waypoints_total[ego_i].detach().cpu().numpy(), decimals=2)

			route_info = {
				'speed': car_data_raw[ego_i]['measurements']["speed"],
				'waypoints': pred_waypoints,
				'target': car_data_raw[ego_i]['measurements']["target_point"],
				'route_length': 0,
				'route_time': 0,
				'drive_length': 0,
				'drive_time': 0
			}

			# 基于 V2X 融合感知结果检测障碍物（ego + CAV + RSU 协同感知，非上帝视角）
			# 通过跨帧追踪判断物体是否运动，静止物体（如停着的车）不触发刹车
			self._vehicle = CarlaDataProvider.get_hero_actor(hero_id=count_i)
			# 前8帧不触发刹车逻辑，等感知稳定
			if step < 32:
				v2x_should_brake = False
				v2x_pedestrian_present = []
				v2x_vehicle_present = []
			else:
				v2x_should_brake = False
				v2x_pedestrian_present = []
				v2x_vehicle_present = []

			# 前8帧重置刹车保持状态
			if step < 32:
				self._v2x_brake_active = False

			# V2X 刹车保持：一旦触发过刹车，持续刹车直到完全停住
			if not hasattr(self, '_v2x_brake_active'):
				self._v2x_brake_active = False

			# ===== V2X 协同感知刹车 =====
			# 无 CAV → ego 无法检测遮挡后的物体 → 不触发刹车 → 盲区碰撞（测试目的）
			# 有 CAV → 融合感知检测到遮挡后的物体 → 触发刹车 → 安全避让
			# 静止物体（如停着的遮挡车）不触发刹车，只有运动物体（自行车/行人）才触发
			# 首帧无历史数据时不触发刹车，等第二帧确认物体确实在运动再刹车

			if len(processed_pred_box) > 0 and self.prev_pred_gt_ids is not None:
				# GT-based matching: use GT box IDs for cross-frame tracking
				ego_theta = car_data_raw[ego_i]['measurements']['theta']
				ego_fwd = np.array([math.cos(ego_theta), math.sin(ego_theta)])
				ego_lat = np.array([-math.sin(ego_theta), math.cos(ego_theta)])

				# Build matched array: matched[i] = prev frame index with same GT ID
				matched = np.full(len(processed_pred_box), -1, dtype=int)
				if pred_gt_id_list is not None:
					for i in range(len(processed_pred_box)):
						gt_id = pred_gt_id_list[i] if i < len(pred_gt_id_list) else -1
						if gt_id == -1:
							continue
						if gt_id in self.prev_pred_gt_ids:
							prev_idx = self.prev_pred_gt_ids.index(gt_id)
							matched[i] = prev_idx

				# Compute IoU between matched current/prev pred boxes in world coords (ego only)
				tracking_csv_rows = []
				try:
					from shapely.geometry import Polygon
				except ImportError:
					Polygon = None
				for i in range(len(processed_pred_box)):
					# 只记录 ego 自己的检测框，跳过 CAV 的框
					if i >= ego_processed_count:
						continue
					gt_id = pred_gt_id_list[i] if i < len(pred_gt_id_list) else -1
					if matched[i] == -1 or gt_id == -1:
						continue
					iou_val = 0.0
					if Polygon is not None:
						# 使用世界坐标计算IoU，消除ego运动的影响
						cur_box_np = cur_boxes_world_corners[i]
						prev_box_np = self.prev_boxes_world_corners[matched[i]]
						poly1 = Polygon(cur_box_np)
						poly2 = Polygon(prev_box_np)
						if poly1.is_valid and poly2.is_valid:
							inter = poly1.intersection(poly2).area
							union = poly1.union(poly2).area
							iou_val = inter / union if union > 0 else 0
					tracking_csv_rows.append({
						'frame_n': step,
						'frame_n_1': self.prev_step,
						'det_box_id': gt_id,
						'iou': round(iou_val, 6)
					})


				# ====== 跨帧追踪 IoU 矩阵 → tracking_matrix_log.csv ====== (每帧只写一次)
				try:
					from shapely.geometry import Polygon as _ShapelyPolygon
				except ImportError:
					_ShapelyPolygon = None
				try:
					import json as _json
					current_agent_states = {}

					# --- ego agent ---
					if ego_processed_count > 0 and pred_gt_id_list is not None:
						ego_corners = []
						ego_gids = []
						for _ei in range(ego_processed_count):
							if _ei < len(cur_boxes_world_corners) and _ei < len(pred_gt_id_list):
								ego_corners.append(cur_boxes_world_corners[_ei])
								ego_gids.append(pred_gt_id_list[_ei])
						if ego_corners:
							current_agent_states['ego'] = {'world_corners': ego_corners, 'gt_ids': ego_gids, 'step': step}
							# 调试：打印 ego 世界坐标框中心（受 PNP_DBG 开关控制）
							if _dbg_step:
								_ec = [f"({c[:,0].mean():.1f},{c[:,1].mean():.1f})" for c in ego_corners]
								print(f"[EGO-BOX-DBG] frame={step} n_boxes={len(ego_corners)} gids={ego_gids} centers={_ec}", flush=True)
								_ego_sizes = []
								_ego_angles = []
								for _ecorner in ego_corners:
									_s0 = np.linalg.norm(_ecorner[1] - _ecorner[0])
									_s1 = np.linalg.norm(_ecorner[2] - _ecorner[1])
									_ego_sizes.append(f'{_s0:.1f}x{_s1:.1f}')
									_edir0 = _ecorner[1] - _ecorner[0]
									_edir1 = _ecorner[2] - _ecorner[1]
									_eang0 = np.degrees(np.arctan2(_edir0[1], _edir0[0]))
									_eang1 = np.degrees(np.arctan2(_edir1[1], _edir1[0]))
									_elong_ang = _eang1 if _s1 > _s0 else _eang0
									_ego_angles.append(f'longAng={_elong_ang:.1f}deg (side0={_eang0:.1f} side1={_eang1:.1f})')
								print(f'[EGO-SIZE-DBG] frame={step} box_sizes={_ego_sizes}', flush=True)
								print(f'[EGO-ORI-DBG] frame={step} orientations={_ego_angles}', flush=True)

					# --- CAV agents ---
					if hasattr(self, '_cav_box_info') and self._cav_box_info is not None:
						for _cav_label, _cav_wcorners, _cav_gids in self._cav_box_info:
							if _cav_wcorners:
								current_agent_states[_cav_label] = {'world_corners': _cav_wcorners, 'gt_ids': _cav_gids, 'step': step}

					# --- 计算每个 agent 的跨帧 IoU ---
					agent_names_ordered = list(current_agent_states.keys())
					tracking_ious = []
					for _agent_label in agent_names_ordered:
						if _agent_label in self.prev_agent_state:
							_prev = self.prev_agent_state[_agent_label]
							_cur = current_agent_states[_agent_label]
							_matched_ious = []
							# 调试：打印前后帧世界坐标框中心（受 PNP_DBG 开关控制）
							if _dbg_step:
								_cur_centers = [f"({c[:,0].mean():.1f},{c[:,1].mean():.1f})" for c in _cur['world_corners']]
								_prev_centers = [f"({c[:,0].mean():.1f},{c[:,1].mean():.1f})" for c in _prev['world_corners']]
								print(f"[TRACK-DBG] frame={step} agent={_agent_label} "
									  f"cur_gids={_cur['gt_ids']} prev_gids={_prev['gt_ids']} "
									  f"cur_centers={_cur_centers} prev_centers={_prev_centers}", flush=True)
							for _ci, _c_gid in enumerate(_cur['gt_ids']):
								if _c_gid == -1:
									continue
								for _pj, _p_gid in enumerate(_prev['gt_ids']):
									if _c_gid == _p_gid and _ShapelyPolygon is not None:
										try:
											_p1 = _ShapelyPolygon(_cur['world_corners'][_ci])
											_p2 = _ShapelyPolygon(_prev['world_corners'][_pj])
											if _p1.is_valid and _p2.is_valid:
												_inter = _p1.intersection(_p2).area
												_union = _p1.union(_p2).area
												_iou_val = _inter / _union if _union > 0 else 0
												_matched_ious.append(_iou_val)
												if _dbg_step:
													_ccx = _cur['world_corners'][_ci][:,0].mean()
													_ccy = _cur['world_corners'][_ci][:,1].mean()
													_pcx = _prev['world_corners'][_pj][:,0].mean()
													_pcy = _prev['world_corners'][_pj][:,1].mean()
													_disp_dx = _ccx - _pcx
													_disp_dy = _ccy - _pcy
													_disp_ang = np.degrees(np.arctan2(_disp_dy, _disp_dx))
													_disp_mag = np.sqrt(_disp_dx**2 + _disp_dy**2)
													_ed0 = _cur['world_corners'][_ci][1] - _cur['world_corners'][_ci][0]
													_ed1 = _cur['world_corners'][_ci][2] - _cur['world_corners'][_ci][1]
													_es0 = np.linalg.norm(_ed0)
													_es1 = np.linalg.norm(_ed1)
													_long_ang = np.degrees(np.arctan2(_ed1[1], _ed1[0])) if _es1 > _es0 else np.degrees(np.arctan2(_ed0[1], _ed0[0]))
													_ang_diff = abs(_disp_ang - _long_ang) % 180
													if _ang_diff > 90: _ang_diff = 180 - _ang_diff
													print(f'[TRACK-ORI-DBG] gid={_c_gid} iou={_iou_val:.4f} disp=({_disp_dx:.2f},{_disp_dy:.2f}) mag={_disp_mag:.2f} dispAng={_disp_ang:.1f} longAng={_long_ang:.1f} angDiff={_ang_diff:.1f}deg', flush=True)
												break
										except:
											pass
							_avg_t = sum(_matched_ious) / len(_matched_ious) if _matched_ious else 0.0
							if _dbg_step:
								print(f"[TRACK-DBG]   avg_iou={_avg_t:.4f} matched={len(_matched_ious)} "
									  f"total_cur={len(_cur['gt_ids'])} total_prev={len(_prev['gt_ids'])}", flush=True)
							tracking_ious.append(round(_avg_t, 6))
						else:
							if _dbg_step:
								print(f"[TRACK-DBG] frame={step} agent={_agent_label} NO PREV STATE", flush=True)
							tracking_ious.append(0.0)

					# --- 写入 tracking_matrix_log.csv ---
					import csv as _csv
					if agent_names_ordered and hasattr(self, 'save_path') and self.save_path is not None and step >= 8:
						_tm_csv_path = os.path.join(str(self.save_path / pathlib.Path("ego_vehicle_{}".format(0))), 'tracking_matrix_log.csv')
						_write_hdr = not os.path.exists(_tm_csv_path)
						with open(_tm_csv_path, 'a', newline='') as _f_tm:
							_w_tm = _csv.DictWriter(_f_tm, fieldnames=['frame', 'agent_names', 'tracking_ious'])
							if _write_hdr:
								_w_tm.writeheader()
							_w_tm.writerow({
								'frame': step,
								'agent_names': _json.dumps(agent_names_ordered),
								'tracking_ious': _json.dumps(tracking_ious)
							})

					# --- 保存当前帧状态供下一帧使用 ---
					for _agent_label in agent_names_ordered:
						self.prev_agent_state[_agent_label] = current_agent_states[_agent_label]
				except Exception as _trk_err:
					print(f"[TRACKING-MATRIX] error: {_trk_err}", flush=True)

				for i in range(len(processed_pred_box)):
					box = processed_pred_box[i]
					loc = torch.mean(box[:4, :2], dim=0)
					x_lat, y_fwd = loc[0].item(), loc[1].item()

					# 检测区域1：正前方近距离障碍物
					in_frontal_zone = (0.5 < y_fwd < 12 and -5.0 < x_lat < 5.0)
					# 检测区域2：侧方穿越区域（自行车/行人从侧面横穿）
					in_crossing_zone = (-1.0 < y_fwd < 12 and -5.0 < x_lat < 5.0)

					if in_frontal_zone or in_crossing_zone:
						if matched[i] == -1:
							# 未匹配到上一帧，可能是误检或新出现的物体，不刹车
							print(f"[V2X-SKIP] 新出现/未匹配物体 (纵向={y_fwd:.1f}m, 横向={x_lat:.1f}m)，忽略")
							continue

						# 匹配到上一帧，计算位移
						displacement = cur_boxes_world[i] - self.prev_boxes_world[matched[i]]
						min_dist = np.linalg.norm(displacement)
						if min_dist < 0.3:
							print(f"[V2X-SKIP] 静止障碍物 (纵向={y_fwd:.1f}m, 横向={x_lat:.1f}m, 位移={min_dist:.3f}m)，忽略")
							continue

						# 运动物体，判断是否为横穿方向
						disp_fwd = np.dot(displacement, ego_fwd)
						disp_lat = np.dot(displacement, ego_lat)
						is_crossing = abs(disp_lat) > abs(disp_fwd)
						# 对向行驶：物体朝ego方向运动（disp_fwd < 0 表示物体向ego靠近）
						is_oncoming = (disp_fwd < -0.2)

						if is_crossing:
							v2x_should_brake = True
							v2x_pedestrian_present.append(i)
							print(f"[V2X-BRAKE] 横穿障碍物 (纵向={y_fwd:.1f}m, 横向={x_lat:.1f}m)，协同感知触发刹车！")
						elif is_oncoming:
							v2x_should_brake = True
							v2x_pedestrian_present.append(i)
							print(f"[V2X-BRAKE] 对向障碍物 (纵向={y_fwd:.1f}m, 横向={x_lat:.1f}m, 前向位移={disp_fwd:.2f}m)，协同感知触发刹车！")
						else:
							print(f"[V2X-SKIP] 同向运动物体 (纵向={y_fwd:.1f}m, 横向={x_lat:.1f}m)，忽略")

			# ====== 独立更新 CAV 的 prev_agent_state（不受 ego 检测框影响）======
			if hasattr(self, '_cav_box_info') and self._cav_box_info is not None:
				try:
					for _cav_label, _cav_wcorners, _cav_gids in self._cav_box_info:
						if _cav_wcorners:
							self.prev_agent_state[_cav_label] = {'world_corners': _cav_wcorners, 'gt_ids': _cav_gids, 'step': step}
				except Exception as _cav_prev_err:
					print(f'[CAV-PREV-UPDATE] error: {_cav_prev_err}', flush=True)

			# 更新上一帧数据（每次调用只更新一次）
			if ego_i == 0:
				self.prev_boxes_world = cur_boxes_world if len(cur_boxes_world) > 0 else None
				self.prev_boxes_world_corners = cur_boxes_world_corners if len(cur_boxes_world_corners) > 0 else None
				self.prev_pred_gt_ids = list(pred_gt_id_list) if pred_gt_id_list is not None else None
				self.prev_processed_pred_box = [processed_pred_box[i] for i in range(len(processed_pred_box))]
				self.prev_step = step

			# V2X 刹车保持：触发后持续刹车直到车速降到 0.5 m/s 以下
			if v2x_should_brake:
				self._v2x_brake_active = True
			if self._v2x_brake_active:
				cur_speed = car_data_raw[ego_i]['measurements']['speed']
				if cur_speed < 0.5:
					self._v2x_brake_active = False
				else:
					v2x_should_brake = True

			route_info["is_pedestrian_present"] = v2x_pedestrian_present
			route_info["is_vehicle_present"] = v2x_vehicle_present
			route_info["should_brake"] = int(v2x_should_brake)

			steer, throttle, brake, meta_infos = self.controller[ego_i].run_step(
				route_info
			)

			# 确保刹车时 throttle 设为 0
			if brake < 0.05:
				brake = 0.0
			if brake > 0.1:
				throttle = 0.0

			# V2X 感知刹车：更激进的刹车逻辑，距离越近刹车越狠
			if v2x_should_brake:
				throttle = 0.0
				cur_speed_v2x = car_data_raw[ego_i]['measurements']['speed']
				# 找到最近的移动障碍物纵向距离
				min_y_fwd = 8.0
				for i in range(len(processed_pred_box)):
					box = processed_pred_box[i]
					loc = torch.mean(box[:4, :2], dim=0)
					y_fwd = loc[1].item()
					if y_fwd < min_y_fwd:
						min_y_fwd = y_fwd
				# 全力刹车
				brake = 1.0  # 无论距离多远，只要检测到障碍物就全力刹车
				print(f"[V2X-DECEL] 距离={min_y_fwd:.1f}m, 当前速度={cur_speed_v2x:.2f}m/s, brake={brake:.2f}")

			# 打印刹车/行驶状态
			cur_speed = car_data_raw[ego_i]['measurements']['speed']
			if brake:
				reasons = []
				if v2x_should_brake:
					reasons.append("V2X感知(移动障碍物)")
				if not v2x_should_brake and isinstance(brake, bool):
					reasons.append("控制器(速度>目标速度*brake_ratio)")
				if isinstance(brake, float) and brake > 0.1 and not v2x_should_brake:
					reasons.append(f"控制器(刹车值={brake:.2f})")
				if not reasons:
					reasons.append(f"其他(brake={brake})")
				print(f"[BRAKE-REASON] 停车! 原因: {' | '.join(reasons)} | 当前速度={cur_speed:.2f}")
			# else:
			# 	print(f"[CONTROL] 正常行驶 | throttle={throttle:.2f}, 当前速度={cur_speed:.2f}")

			control = carla.VehicleControl()
			control.steer = float(steer)
			control.throttle = float(throttle)
			control.brake = float(brake)

			# if step % 2 != 0 and step > 4:
			# 	control = self.prev_control[ego_i]
			# else:
			# 	self.prev_control[ego_i] = control
			self.prev_control[ego_i] = control

			control_all.append(control)
			
			#### useful for a extral expert decision
			# self._vehicle = CarlaDataProvider.get_hero_actor(hero_id=count_i)
			# ### decision from expert
			# self.should_brake = self._should_brake()

			# route_info["is_junction"] = self.is_junction
			# route_info["is_vehicle_present"] = self.is_vehicle_present
			# route_info["is_bike_present"] = self.is_bike_present
			# # route_info["is_lane_vehicle_present"] = self.is_lane_vehicle_present
			# # route_info["is_junction_vehicle_present"] = self.is_junction_vehicle_present
			# route_info["is_pedestrian_present"] = self.is_pedestrian_present
			# route_info["should_brake"] = int(self.should_brake)

			route_info['speed'] = route_info['speed'].tolist()
			route_info['target'] = route_info['target'].tolist()
			route_info['steer'] = float(steer)
			route_info['throttle'] = float(throttle)
			route_info['brake'] = float(brake)
			route_info['lidar_pose_x'] = car_data_raw[ego_i]['measurements']["lidar_pose_x"]
			route_info['lidar_pose_y'] = car_data_raw[ego_i]['measurements']["lidar_pose_y"]
			route_info['theta'] = float(car_data_raw[ego_i]['measurements']["theta"])
			route_info['waypoints'] = route_info['waypoints'].tolist()

			# 存储可视化数据
			# tick_data[ego_i] 是用于存储当前车辆仿真信息的字典。
			tick_data[ego_i]["planning"] = route_info	# "planning" 键存储 route_info，包括速度、路径、目标点等信息。

			# 获取 BEV（鸟瞰图）数据
            # 从 planning_input（规划模块的输入）中提取表示动态物体（如其他车辆）的占用栅格图。
			cur_actors = planning_input["occupancy"][ego_i][-1][:3].cpu().permute(1, 2, 0).contiguous().numpy()
			# 提取表示静态环境（如道路）的鸟瞰图。
			cur_bev = (planning_input["occupancy"][ego_i][-1][-1:].cpu().permute(1, 2, 0).repeat(1, 1, 3)*120).contiguous().numpy()
			
			'''
				np.where() 选择 BEV 图像中的不同部分：
				若 cur_actors 像素值大于 5，则选用 cur_actors。
				否则，使用 cur_bev。
			'''
			tick_data[ego_i]["map"] = np.where(cur_actors.sum(axis=2, keepdims=True)>5, cur_actors, cur_bev)
			# pdb.set_trace()
			tick_data[ego_i]["map"] = (tick_data[ego_i]["map"]/tick_data[ego_i]["map"].max()*255).astype(np.uint8)
			# 192, 96, 3
			# planning_input["occupancy"][ego_i][-1][0] = perception_total_total[ego_i][-1]
			cur_actors = planning_input["occupancy"][ego_i][-1][:3].cpu().permute(1, 2, 0).contiguous().numpy()
			cur_bev = (planning_input["occupancy"][ego_i][-1][-1:].cpu().permute(1, 2, 0).repeat(1, 1, 3)*120).contiguous().numpy()
			tick_data[ego_i]["map_gt"] = np.where(cur_actors.sum(axis=2, keepdims=True)>5, cur_actors, cur_bev)
			# pdb.set_trace()
			tick_data[ego_i]["map_gt"] = (tick_data[ego_i]["map_gt"]/tick_data[ego_i]["map_gt"].max()*255).astype(np.uint8)
			# 192, 96, 3
			tick_data[ego_i]["map_t1"] = planning_input["occupancy"][ego_i][-2][:3].cpu().permute(1, 2, 0).numpy()

			# tick_data[ego_i]["map_gt"] = perception_total[ego_i][-1][:3].cpu().permute(1, 2, 0).numpy()
			# rgb_raw：前视 RGB 图像，直接从 car_data_raw 获取。
			# for key, value in car_data_raw[ego_i].items():
			# 	print(key)
			# tick_data[ego_i]["rgb_bev"] = car_data_raw[ego_i]["bev"]
			tick_data[ego_i]["rgb_raw"] = car_data_raw[ego_i]["rgb_front"]
			# print(car_data_raw[ego_i]["rgb_front"].shape)
			# print(batch_data[ego_i]["lidar"].shape)

			# lidar：自车激光雷达投影，调整维度并缩放到 0-255，旋转 90 度。
			# car_data[ego_i]["lidar_original"]：原始点云。
			tick_data[ego_i]["lidar"] = np.rot90((np.transpose(car_data[ego_i]["lidar_original"], (1, 2, 0))*127).astype(np.uint8), k=1, axes=(1,0))
			try:
				tick_data[ego_i]["lidar_rsu"] = np.rot90((np.transpose(rsu_data[ego_i]["lidar_original"], (1, 2, 0))*127).astype(np.uint8), k=1, axes=(1,0))
			except:
				tick_data[ego_i]["lidar_rsu"] = np.ones_like(tick_data[ego_i]["lidar"])
			# tick_data[ego_i]["rgb_left_raw"] = car_data_raw[ego_i]["rgb_left"]	# 左视 RGB 图像。
			# tick_data[ego_i]["rgb_right_raw"] = car_data_raw[ego_i]["rgb_right"]	# 右视 RGB 图像。
			# print(tick_data[ego_i]["rgb_raw"].shape)
			# print(tick_data[ego_i]["map"].shape)
			# raise ValueError
			# pdb.set_trace()
			# 在地图 (tick_data[ego_i]["map"]) 上绘制轨迹点, 并且画为红色
			for t_i in range(10):
				# pred_waypoints[t_i] 是预测轨迹中的第 t_i 个点。
				tick_data[ego_i]["map"][int(pred_waypoints[t_i][1]*4+144), int(pred_waypoints[t_i][0]*4+48)] = np.array([255, 0, 0])
				# tick_data[ego_i]["map"] = cv2.circle(tick_data[ego_i]["map"], (int(pred_waypoints[t_i][1]*4+144), int(pred_waypoints[t_i][0]*4+48)), radius=2, color=(255, 255, 255))

			# 在地图上绘制预测框（红色）
			if len(processed_pred_box) > 0:
				for box_idx in range(len(processed_pred_box)):
					box = processed_pred_box[box_idx].cpu().numpy()
					# 取 BEV 四角坐标 (4, 2): y_forward, x_lateral
					corners = box[:4, :2]
					# 转换为像素坐标: x_pixel = x * 4 + 144, y_pixel = y * 4 + 48
					pts = np.array([
						[int(corners[i, 1] * 4 + 144), int(corners[i, 0] * 4 + 48)]
						for i in range(4)
					])
					# 过滤掉超出范围的点
					h, w = tick_data[ego_i]["map"].shape[:2]
					pts = np.array([pt for pt in pts if 0 <= pt[0] < h and 0 <= pt[1] < w])
					if len(pts) >= 2:
						for k in range(len(pts)):
							cv2.line(tick_data[ego_i]["map"],
									(pts[k][1], pts[k][0]),
									(pts[(k+1) % len(pts)][1], pts[(k+1) % len(pts)][0]),
									(255, 0, 0), 1, cv2.LINE_AA)

			# 调整可视化数据尺寸
			tick_data[ego_i]["map"] = cv2.resize(tick_data[ego_i]["map"], (300, 1100))
			# print(tick_data[ego_i]["map"].shape)
			tick_data[ego_i]["rgb"] = cv2.resize(tick_data[ego_i]["rgb_raw"], (800, 1100))
			# tick_data[ego_i]["rgb"] = cv2.resize(tick_data[ego_i]["rgb_bev"], (800, 1100))

			# tick_data[ego_i]["lidar"] = cv2.resize(tick_data[ego_i]["lidar"], (600, 600))
			# tick_data[ego_i]["lidar_rsu"] = cv2.resize(tick_data[ego_i]["lidar_rsu"], (600, 600))
			# tick_data[ego_i]["rgb_left"] = cv2.resize(tick_data[ego_i]["rgb_left_raw"], (200, 150)) # 左右视图调整为 200x150。
			# tick_data[ego_i]["rgb_right"] = cv2.resize(tick_data[ego_i]["rgb_right_raw"], (200, 150))
			# tick_data[ego_i]["rgb_focus"] = cv2.resize(tick_data[ego_i]["rgb_raw"][244:356, 344:456], (150, 150))
			
			# 生成 control 文本，rgb图像下面的文字
			if len(rsu_data_raw)>0:
				tick_data[ego_i]["control"] = "throttle: %.2f, steer: %.2f, brake: %.2f, ego: %.2f, %.2f/rsu: %.2f, %.2f" % (
					control.throttle,
					control.steer,
					control.brake,
					car_data_raw[ego_i]['measurements']["lidar_pose_x"],
					car_data_raw[ego_i]['measurements']["lidar_pose_y"],
					rsu_data_raw[ego_i]['measurements']["lidar_pose_x"],
					rsu_data_raw[ego_i]['measurements']["lidar_pose_y"],
				)
			else:
				tick_data[ego_i]["control"] = "throttle: %.2f, steer: %.2f, brake: %.2f, ego: %.2f, %.2f/rsu: None" % (
					control.throttle,
					control.steer,
					control.brake,
					car_data_raw[ego_i]['measurements']["lidar_pose_x"],
					car_data_raw[ego_i]['measurements']["lidar_pose_y"]
				)
			meta_infos[2] += ", target point: %.2f, %.2f" % (batch_data['target'][ego_i][0], batch_data['target'][ego_i][1])
			tick_data[ego_i]["meta_infos"] = meta_infos
			tick_data[ego_i]["mes"] = "speed: %.2f" % car_data_raw[ego_i]['measurements']["speed"]
			tick_data[ego_i]["time"] = "time: %.3f" % timestamp

			tick_data[ego_i]['bev_detection'] = bev_detection_image

			# 您可能需要调整它的尺寸以适应您的最终布局
			if tick_data[ego_i]['bev_detection'] is not None:
				tick_data[ego_i]['bev_detection'] = cv2.resize(tick_data[ego_i]['bev_detection'], (500, 1100)) # 示例尺寸

			# NOTE: to-be check
			# surface = self._hic.run_interface(tick_data[ego_i])	# 生成包含 RGB、激光雷达、地图等的可视化界面。
			# tick_data[ego_i]["surface"] = surface
		
		# if SAVE_PATH is not None:
		# 	self.save(tick_data, step)
		
		return control_all

	def save(self, tick_data, frame):
		if frame % self.skip_frames != 0:
			return
		for ego_i in range(self.ego_vehicles_num):
			folder_path = self.save_path / pathlib.Path("ego_vehicle_{}".format(ego_i))
			if not os.path.exists(folder_path):
				os.mkdir(folder_path)
			Image.fromarray(tick_data[ego_i]["surface"]).save(
				folder_path / ("%04d.jpg" % frame)
			)
			with open(folder_path / ("%04d.json" % frame), 'w') as f:
				json.dump(tick_data[ego_i]['planning'], f, indent=4)
		return

	def generate_last_info(self, measurements_last):
		# print(measurements_last.keys())
		ego_theta = measurements_last["theta"]
		ego_x = measurements_last["gps_x"]
		ego_y = measurements_last["gps_y"]

		egp_pos_last = {
			"x": ego_y,
			"y": -ego_x,
			"theta": ego_theta
		}

		R = np.array(
			[
				[np.cos(ego_theta), -np.sin(ego_theta)],
				[np.sin(ego_theta), np.cos(ego_theta)],
			]
		)

		ego_last = {
			'egp_pos_last': egp_pos_last,
			'ego_x': ego_x,
			'ego_y': ego_y,
			'ego_theta': ego_theta,
			'R': R,
			'local_command_point': measurements_last['target_point']
		}
		return ego_last
	
	def reduce_image(self, img, pixel_per_meter=1):
		img_after = block_reduce(img, block_size=(pixel_per_meter, pixel_per_meter), func=np.mean)
		# occ_map: 75, 75
		
		img_after = np.clip(img_after, 0.0, 255.0)
		# TODO: change it into auto calculation
		img_after = torch.from_numpy(img_after[:48*8, 48*4:48*8])

		return img_after
	
	def check_data(self, raw_data, car=True):
		mask = []
		data = [] # without None
		for i in raw_data:
			if i is not None:
				mask.append(1) # filter the data!
				data.append(self.preprocess_data(copy.deepcopy(i), car=car))
			else:
				mask.append(0)
				data.append(0)
		return data, mask
	
	def preprocess_data(self, data, car=True):
		output_record = {
		}
		
		##########
		## load and pre-process images
		##########
		
		##########
		## load environment data and control signal
		##########    
		measurements = data['measurements']
		cmd_one_hot = [0, 0, 0, 0, 0, 0]
		if not car:
			measurements['command'] = -1
			measurements["speed"] = 0
			measurements['target_point'] = np.array([0, 0])
		cmd = measurements['command'] - 1
		if cmd < 0:
			cmd = 3
		cmd_one_hot[cmd] = 1
		cmd_one_hot.append(measurements["speed"])
		mes = np.array(cmd_one_hot)
		mes = torch.from_numpy(mes).cuda().float()

		output_record["measurements"] = mes
		output_record['command'] = cmd

		lidar_pose_x = measurements["lidar_pose_x"]
		lidar_pose_y = measurements["lidar_pose_y"]
		lidar_theta = measurements["theta"] + np.pi
		
		output_record['lidar_pose'] = np.array([-lidar_pose_y, lidar_pose_x, lidar_theta])

		## 计算density map中心点的世界坐标，目前density map预测范围为左右10m前18m后2m
		detmap_pose_x = measurements['lidar_pose_x'] + self.distance_to_map_center*np.cos(measurements["theta"]-np.pi/2)
		detmap_pose_y = measurements['lidar_pose_y'] + self.distance_to_map_center*np.sin(measurements["theta"]-np.pi/2)
		detmap_theta = measurements["theta"] + np.pi/2
		output_record['detmap_pose'] = np.array([-detmap_pose_y, detmap_pose_x, detmap_theta])
		output_record["target_point"] = torch.from_numpy(measurements['target_point']).cuda().float()
		
		##########
		## load and pre-process LiDAR from 3D point cloud to 2D map
		##########
		lidar_unprocessed = data['lidar'][:, :3]
		# print(lidar_unprocessed.shape)
		lidar_unprocessed[:, 1] *= -1
		if not car:
			lidar_unprocessed[:, 2] = lidar_unprocessed[:, 2] + np.array([measurements["lidar_pose_z"]])[np.newaxis, :] - np.array([2.1])[np.newaxis, :] 
		
		lidar_processed = self.lidar_to_histogram_features(
			lidar_unprocessed, crop=self.input_lidar_size, lidar_range=self.lidar_range
		)        
		# if self.lidar_transform is not None:
		# 	lidar_processed = self.lidar_transform(lidar_processed)
		output_record["lidar_original"] = lidar_processed

		# lidar_unprocessed[:, 0] *= -1

		# voxel_dict = self.voxel_preprocess.preprocess(lidar_unprocessed)
		# output_record["lidar"] = voxel_dict
		return output_record

	def collect_actor_data_with_visibility(self, measurements, lidar_data):
		lidar_data = lidar_data[:, :3]
		lidar_data[:, 1] *= -1
		actors_data = self.collect_actor_data()
		original_actors_data = copy.deepcopy(actors_data)

		ego_x = measurements["lidar_pose_x"]
		ego_y = measurements["lidar_pose_y"]
		ego_z = measurements["lidar_pose_z"]
		ego_theta = measurements["theta"] + np.pi # !note, plus pi in extra.
		# rotate counterclockwise by ego_theta
		R = np.array(
			[
				[np.cos(ego_theta), -np.sin(ego_theta)],
				[np.sin(ego_theta), np.cos(ego_theta)],
			]
		)

		for _id in actors_data.keys():
			raw_loc = actors_data[_id]['loc'][:2]
			new_loc = R.T.dot(np.array([raw_loc[0] - ego_x , raw_loc[1] - ego_y]))
			new_loc[1] = -new_loc[1]
			actors_data[_id]['loc'][:2] = np.array(new_loc)
			actors_data[_id]['loc'][2] -= (actors_data[_id]['box'][2] + ego_z)
			raw_ori = actors_data[_id]['ori'][:2]
			new_ori = R.T.dot(np.array([raw_ori[0], raw_ori[1]]))
			actors_data[_id]['ori'][:2] = np.array(new_ori)
		
		boxes_corner = [] # pose and orientation of the box,
				# (x, y, z, scale_x, scale_y, scale_z, yaw)
		id_map = {}
		count = 0
		for _id in actors_data.keys():
			cur_data = actors_data[_id]
			yaw = get_yaw_angle(cur_data['ori'][:2])
			cur_data['loc'][2] += cur_data['box'][2]
			boxes_corner.append(cur_data['loc']+ [i*2 for i in cur_data['box']] + [yaw])
			id_map[count] = _id
			count += 1
		boxes_corner = np.array(boxes_corner)   

		corners = boxes_to_corners_3d(boxes_corner, order='lwh')

		lidar_visible = []
		# print(lidar_unprocessed[:20])
		for N in range(boxes_corner.shape[0]):
			if actors_data[id_map[N]]['tpe']==2:
				original_actors_data[id_map[N]]['lidar_visible'] = 0
				original_actors_data[id_map[N]]['camera_visible'] = 0
				continue
			num_lidar_points = get_points_in_rotated_box_3d(lidar_data, corners[N])
			# print(len(num_lidar_points))
			if len(num_lidar_points)>8:
				original_actors_data[id_map[N]]['lidar_visible'] = 1
				original_actors_data[id_map[N]]['camera_visible'] = 0
				lidar_visible += [1]
			else:
				original_actors_data[id_map[N]]['lidar_visible'] = 0
				original_actors_data[id_map[N]]['camera_visible'] = 0
				lidar_visible += [0]
		# print(lidar_visible)
		return original_actors_data

	def collect_actor_data(self):
		data = {}
		vehicles = CarlaDataProvider.get_world().get_actors().filter("*vehicle*")
		for actor in vehicles:
			loc = actor.get_location()
			if loc.z<-1:
				continue
			_id = actor.id
			data[_id] = {}
			data[_id]["loc"] = [loc.x, loc.y, loc.z]
			ori = actor.get_transform().rotation.get_forward_vector()
			data[_id]["ori"] = [ori.x, ori.y, ori.z]
			box = actor.bounding_box.extent
			data[_id]["box"] = [box.x, box.y, box.z]
			vel = actor.get_velocity()
			data[_id]["vel"] = [vel.x, vel.y, vel.z]
			if actor.type_id=="vehicle.diamondback.century":
				data[_id]["tpe"] = 3
			else:
				data[_id]["tpe"] = 0
		
		walkers = CarlaDataProvider.get_world().get_actors().filter("*walker*")
		for actor in walkers:
			loc = actor.get_location()
			if loc.z<-1:
				continue
			_id = actor.id
			data[_id] = {}
			data[_id]["loc"] = [loc.x, loc.y, loc.z]
			ori = actor.get_transform().rotation.get_forward_vector()
			data[_id]["ori"] = [ori.x, ori.y, ori.z]
			try:
				box = actor.bounding_box.extent
				data[_id]["box"] = [box.x, box.y, box.z]
			except:
				data[_id]["box"] = [1, 1, 1]
			try:
				vel = actor.get_velocity()
				data[_id]["vel"] = [vel.x, vel.y, vel.z]
			except:
				data[_id]["vel"] = [0, 0, 0]
			data[_id]["tpe"] = 1

		return data

	def _should_brake(self, command=None):
		actors = CarlaDataProvider.get_world().get_actors()
		self._map = CarlaDataProvider.get_world().get_map()

		vehicle_list = actors.filter("*vehicle*")
		vehicle_list = list(vehicle_list)
		
		# 尝试不同方式找行人
		walker_list = actors.filter("*walker*")
		walker_list = list(walker_list)
		if not walker_list:
			# 尝试其他可能的过滤器
			walker_list = actors.filter("walker.*")
			walker_list = list(walker_list)
		if not walker_list:
			# 最后的尝试：获取所有actor，手动过滤可能的行人
			all_actors = list(actors)
			walker_list = [a for a in all_actors if 'pedestrian' in a.type_id.lower() or 'walker' in a.type_id.lower() or a.type_id.endswith('.pedestrian')]

		vehicle = self._is_vehicle_hazard(vehicle_list, command)
		walker = self._is_walker_hazard(walker_list)
		bike = self._is_bike_hazard(vehicle_list)
		# stop_sign = self._is_stop_sign_hazard(actors.filter("*stop*"))

		# record the reason for braking
		self.is_vehicle_present = [x.id for x in vehicle]
		# self.is_lane_vehicle_present = [x.id for x in lane_vehicle]
		# self.is_junction_vehicle_present = [x.id for x in junction_vehicle]
		self.is_pedestrian_present = [x.id for x in walker]
		self.is_bike_present = [x.id for x in bike]
		# self.is_red_light_present = [x.id for x in light]
		# self.is_stop_sign_present = [x.id for x in stop_sign]

		self.is_junction = self._map.get_waypoint(
			self._vehicle.get_location()
		).is_junction

		return any(
			len(x) > 0
			for x in [
				vehicle,
				# lane_vehicle,
				# junction_vehicle,
				bike,
				walker,
			]
		)

	def _is_actor_affected_by_stop(self, actor, stop, multi_step=20):
		"""
		Check if the given actor is affected by the stop
		"""
		affected = False
		# first we run a fast coarse test
		current_location = actor.get_location()
		stop_location = stop.get_transform().location
		if stop_location.distance(current_location) > self.PROXIMITY_THRESHOLD:
			return affected

		stop_t = stop.get_transform()
		transformed_tv = stop_t.transform(stop.trigger_volume.location)

		# slower and accurate test based on waypoint's horizon and geometric test
		list_locations = [current_location]
		waypoint = self._map.get_waypoint(current_location)
		for _ in range(multi_step):
			if waypoint:
				waypoint = waypoint.next(self.WAYPOINT_STEP)[0]
				if not waypoint:
					break
				list_locations.append(waypoint.transform.location)

		for actor_location in list_locations:
			if self._point_inside_boundingbox(
				actor_location, transformed_tv, stop.trigger_volume.extent
			):
				affected = True

		return affected

	def _is_junction_vehicle_hazard(self, vehicle_list, command):
		res = []
		o1 = _orientation(self._vehicle.get_transform().rotation.yaw)
		x1 = self._vehicle.bounding_box.extent.x
		p1 = (
			self._vehicle.get_location()
			+ x1 * self._vehicle.get_transform().get_forward_vector()
		)
		w1 = self._map.get_waypoint(p1)
		s1 = np.linalg.norm(_numpy(self._vehicle.get_velocity()))
		if command == RoadOption.RIGHT:
			shift_angle = 25
		elif command == RoadOption.LEFT:
			shift_angle = -25
		else:
			shift_angle = 0
		v1 = (4 * s1 + 5) * _orientation(
			self._vehicle.get_transform().rotation.yaw + shift_angle
		)

		for target_vehicle in vehicle_list:
			if target_vehicle.id == self._vehicle.id:
				continue

			o2 = _orientation(target_vehicle.get_transform().rotation.yaw)
			o2_left = _orientation(target_vehicle.get_transform().rotation.yaw - 15)
			o2_right = _orientation(target_vehicle.get_transform().rotation.yaw + 15)
			x2 = target_vehicle.bounding_box.extent.x

			p2 = target_vehicle.get_location()
			p2_hat = p2 - (x2 + 2) * target_vehicle.get_transform().get_forward_vector()
			w2 = self._map.get_waypoint(p2)
			s2 = np.linalg.norm(_numpy(target_vehicle.get_velocity()))

			v2 = (4 * s2 + 2 * x2 + 6) * o2
			v2_left = (4 * s2 + 2 * x2 + 6) * o2_left
			v2_right = (4 * s2 + 2 * x2 + 6) * o2_right

			angle_between_heading = np.degrees(np.arccos(np.clip(o1.dot(o2), -1, 1)))

			if self._vehicle.get_location().distance(p2) > 20:
				continue
			if w1.is_junction == False and w2.is_junction == False:
				continue
			if angle_between_heading < 15.0 or angle_between_heading > 165:
				continue
			collides, collision_point = get_collision(
				_numpy(p1), v1, _numpy(p2_hat), v2
			)
			if collides is None:
				collides, collision_point = get_collision(
					_numpy(p1), v1, _numpy(p2_hat), v2_left
				)
			if collides is None:
				collides, collision_point = get_collision(
					_numpy(p1), v1, _numpy(p2_hat), v2_right
				)

			light = self._find_closest_valid_traffic_light(
				target_vehicle.get_location(), min_dis=10
			)
			if (
				light is not None
				and (self._vehicle.get_traffic_light_state()
				== carla.libcarla.TrafficLightState.Yellow or self._vehicle.get_traffic_light_state()
				== carla.libcarla.TrafficLightState.Red)
			):
				continue
			if collides:
				res.append(target_vehicle)
		return res

	def _is_lane_vehicle_hazard(self, vehicle_list, command):
		res = []
		if (
			command != RoadOption.CHANGELANELEFT
			and command != RoadOption.CHANGELANERIGHT
		):
			return []

		z = self._vehicle.get_location().z
		w1 = self._map.get_waypoint(self._vehicle.get_location())
		o1 = _orientation(self._vehicle.get_transform().rotation.yaw)
		p1 = self._vehicle.get_location()

		yaw_w1 = w1.transform.rotation.yaw
		lane_width = w1.lane_width
		location_w1 = w1.transform.location

		lft_shift = 0.5
		rgt_shift = 0.5
		if command == RoadOption.CHANGELANELEFT:
			rgt_shift += 1
		else:
			lft_shift += 1

		lft_lane_wp = self.rotate_point(
			carla.Vector3D(lft_shift * lane_width, 0.0, location_w1.z), yaw_w1 + 90
		)
		lft_lane_wp = location_w1 + carla.Location(lft_lane_wp)
		rgt_lane_wp = self.rotate_point(
			carla.Vector3D(rgt_shift * lane_width, 0.0, location_w1.z), yaw_w1 - 90
		)
		rgt_lane_wp = location_w1 + carla.Location(rgt_lane_wp)

		for target_vehicle in vehicle_list:
			if target_vehicle.id == self._vehicle.id:
				continue

			w2 = self._map.get_waypoint(target_vehicle.get_location())
			o2 = _orientation(target_vehicle.get_transform().rotation.yaw)
			p2 = target_vehicle.get_location()
			x2 = target_vehicle.bounding_box.extent.x
			p2_hat = p2 - target_vehicle.get_transform().get_forward_vector() * x2 * 2
			s2 = (
				target_vehicle.get_velocity()
				+ target_vehicle.get_transform().get_forward_vector() * x2
			)
			s2_value = max(
				12,
				2
				+ 2 * x2
				+ 3.0 * np.linalg.norm(_numpy(target_vehicle.get_velocity())),
			)

			distance = p1.distance(p2)

			if distance > s2_value:
				continue
			if w1.road_id != w2.road_id or w1.lane_id * w2.lane_id < 0:
				continue
			if command == RoadOption.CHANGELANELEFT:
				if w1.lane_id > 0:
					if w2.lane_id != w1.lane_id - 1:
						continue
				if w1.lane_id < 0:
					if w2.lane_id != w1.lane_id + 1:
						continue
			if command == RoadOption.CHANGELANERIGHT:
				if w1.lane_id > 0:
					if w2.lane_id != w1.lane_id + 1:
						continue
				if w1.lane_id < 0:
					if w2.lane_id != w1.lane_id - 1:
						continue

			if self._are_vehicles_crossing_future(p2_hat, s2, lft_lane_wp, rgt_lane_wp):
				res.append(target_vehicle)
		return res

	def _are_vehicles_crossing_future(self, p1, s1, lft_lane, rgt_lane):
		p1_hat = carla.Location(x=p1.x + 3 * s1.x, y=p1.y + 3 * s1.y)
		line1 = shapely.geometry.LineString([(p1.x, p1.y), (p1_hat.x, p1_hat.y)])
		line2 = shapely.geometry.LineString(
			[(lft_lane.x, lft_lane.y), (rgt_lane.x, rgt_lane.y)]
		)
		inter = line1.intersection(line2)
		return not inter.is_empty

	def _is_stop_sign_hazard(self, stop_sign_list):
		res = []
		if self._affected_by_stop[self.vehicle_num]:
			if not self._stop_completed[self.vehicle_num]:
				current_speed = self._get_forward_speed()
				if current_speed < self.SPEED_THRESHOLD:
					self._stop_completed[self.vehicle_num] = True
					return res
				else:
					return [self._target_stop_sign[self.vehicle_num]]
			else:
				# reset if the ego vehicle is outside the influence of the current stop sign
				if not self._is_actor_affected_by_stop(
					self._vehicle, self._target_stop_sign[self.vehicle_num]
				):
					self._affected_by_stop[self.vehicle_num] = False
					self._stop_completed[self.vehicle_num] = False
					self._target_stop_sign[self.vehicle_num] = None
				return res

		ve_tra = self._vehicle.get_transform()
		ve_dir = ve_tra.get_forward_vector()

		wp = self._map.get_waypoint(ve_tra.location)
		wp_dir = wp.transform.get_forward_vector()

		dot_ve_wp = ve_dir.x * wp_dir.x + ve_dir.y * wp_dir.y + ve_dir.z * wp_dir.z

		if dot_ve_wp > 0:  # Ignore all when going in a wrong lane
			for stop_sign in stop_sign_list:
				if self._is_actor_affected_by_stop(self._vehicle, stop_sign):
					# this stop sign is affecting the vehicle
					self._affected_by_stop[self.vehicle_num] = True
					self._target_stop_sign[self.vehicle_num] = stop_sign
					res.append(self._target_stop_sign[self.vehicle_num])

		return res

	def _is_light_red(self, lights_list):
		if (
			self._vehicle.get_traffic_light_state()
			== carla.libcarla.TrafficLightState.Yellow or self._vehicle.get_traffic_light_state()
			== carla.libcarla.TrafficLightState.Red
		):
			affecting = self._vehicle.get_traffic_light()

			for light in self._traffic_lights:
				if light.id == affecting.id:
					return [light]

		light = self._find_closest_valid_traffic_light(
			self._vehicle.get_location(), min_dis=8
		)
		if light is not None and (self._vehicle.get_traffic_light_state()
			== carla.libcarla.TrafficLightState.Yellow or self._vehicle.get_traffic_light_state()
			== carla.libcarla.TrafficLightState.Red):
			return [light]
		return []

	def _find_closest_valid_traffic_light(self, loc, min_dis):
		wp = self._map.get_waypoint(loc)
		min_wp = None
		min_distance = min_dis
		for waypoint in self._list_traffic_waypoints:
			if waypoint.road_id != wp.road_id or waypoint.lane_id * wp.lane_id < 0:
				continue
			dis = loc.distance(waypoint.transform.location)
			if dis <= min_distance:
				min_distance = dis
				min_wp = waypoint
		if min_wp is None:
			return None
		else:
			return self._dict_traffic_lights[min_wp][0]

	def _is_walker_hazard(self, walkers_list):
		res = []
		p1 = _numpy(self._vehicle.get_location())
		v1 = 10.0 * _orientation(self._vehicle.get_transform().rotation.yaw)

		for walker in walkers_list:
			v2_hat = _orientation(walker.get_transform().rotation.yaw)
			s2 = np.linalg.norm(_numpy(walker.get_velocity()))

			if s2 < 0.05:
				v2_hat *= s2

			p2 = -3.0 * v2_hat + _numpy(walker.get_location())
			v2 = 8.0 * v2_hat

			collides, collision_point = get_collision(p1, v1, p2, v2)

			if collides:
				res.append(walker)

		return res

	def _is_bike_hazard(self, bikes_list):
		res = []
		o1 = _orientation(self._vehicle.get_transform().rotation.yaw)
		v1_hat = o1
		p1 = _numpy(self._vehicle.get_location())
		v1 = 10.0 * o1

		for bike in bikes_list:
			o2 = _orientation(bike.get_transform().rotation.yaw)
			s2 = np.linalg.norm(_numpy(bike.get_velocity()))
			v2_hat = o2
			p2 = _numpy(bike.get_location())

			p2_p1 = p2 - p1
			distance = np.linalg.norm(p2_p1)
			p2_p1_hat = p2_p1 / (distance + 1e-4)

			angle_to_car = np.degrees(np.arccos(np.clip(v1_hat.dot(p2_p1_hat), -1, 1)))
			angle_between_heading = np.degrees(np.arccos(np.clip(o1.dot(o2), -1, 1)))

			# to consider -ve angles too
			angle_to_car = min(angle_to_car, 360.0 - angle_to_car)
			angle_between_heading = min(
				angle_between_heading, 360.0 - angle_between_heading
			)
			if distance > 20:
				continue
			if angle_to_car > 30:
				continue
			if angle_between_heading < 80 and angle_between_heading > 100:
				continue

			p2_hat = -2.0 * v2_hat + _numpy(bike.get_location())
			v2 = 7.0 * v2_hat

			collides, collision_point = get_collision(p1, v1, p2_hat, v2)

			if collides:
				res.append(bike)

		return res

	def _is_vehicle_hazard(self, vehicle_list, command=None):
		res = []
		z = self._vehicle.get_location().z

		o1 = _orientation(self._vehicle.get_transform().rotation.yaw)
		p1 = _numpy(self._vehicle.get_location())
		s1 = max(
			10, 3.0 * np.linalg.norm(_numpy(self._vehicle.get_velocity()))
		)  # increases the threshold distance
		s1a = np.linalg.norm(_numpy(self._vehicle.get_velocity()))
		w1 = self._map.get_waypoint(self._vehicle.get_location())
		v1_hat = o1
		v1 = s1 * v1_hat

		for target_vehicle in vehicle_list:
			if target_vehicle.id == self._vehicle.id:
				continue
			if not target_vehicle.is_alive:
				continue

			o2 = _orientation(target_vehicle.get_transform().rotation.yaw)
			p2 = _numpy(target_vehicle.get_location())
			s2 = max(5.0, 2.0 * np.linalg.norm(_numpy(target_vehicle.get_velocity())))
			s2a = np.linalg.norm(_numpy(target_vehicle.get_velocity()))
			w2 = self._map.get_waypoint(target_vehicle.get_location())
			v2_hat = o2
			v2 = s2 * v2_hat

			p2_p1 = p2 - p1
			distance = np.linalg.norm(p2_p1)
			p2_p1_hat = p2_p1 / (distance + 1e-4)

			angle_to_car = np.degrees(np.arccos(np.clip(v1_hat.dot(p2_p1_hat), -1, 1)))
			angle_between_heading = np.degrees(np.arccos(np.clip(o1.dot(o2), -1, 1)))

			# to consider -ve angles too
			angle_to_car = min(angle_to_car, 360.0 - angle_to_car)
			angle_between_heading = min(
				angle_between_heading, 360.0 - angle_between_heading
			)

			if (
				not w2.is_junction
				and angle_between_heading > 45.0
				and s2a < 0.5
				and distance > 4
			):
				if w1.road_id != w2.road_id:
					continue
			if (angle_between_heading < 15
				and w1.road_id == w2.road_id
				and w1.lane_id != w2.lane_id
				and command != RoadOption.CHANGELANELEFT
				and command != RoadOption.CHANGELANERIGHT
			):
				continue

			if angle_between_heading > 60.0 and not (
				angle_to_car < 15 and distance < s1
			):
				continue
			elif angle_to_car > 30.0:
				continue
			elif distance > s1:
				continue

			res.append(target_vehicle)

		return res

	# load data
	def _load_image(self, path):
		try:
			img = Image.open(self.root_path + path)
		except Exception as e:
			print('[Error] Can not find the IMAGE path.')
			n = path[-8:-4]
			new_path = path[:-8] + "%04d.jpg" % (int(n) - 1)
			img = Image.open(self.root_path + new_path)
		return img
	
	def _load_json(self, path):
		try:
			json_value = json.load(open(self.root_path + path))
		except Exception as e:
			print('[Error] Can not find the JSON path.')
			n = path[-9:-5]
			new_path = path[:-9] + "%04d.json" % (int(n) - 1)
			json_value = json.load(open(self.root_path + new_path))
		return json_value

	def _load_npy(self, path):
		try:
			array = np.load(self.root_path + path, allow_pickle=True)
		except Exception as e:
			print('[Error] Can not find the NPY path.')
			n = path[-8:-4]
			new_path = path[:-8] + "%04d.npy" % (int(n) - 1)
			array = np.load(self.root_path + new_path, allow_pickle=True)
		return array
	
	def lidar_to_histogram_features(self, lidar, crop=256, lidar_range=[28,28,28,28]):
		"""
		Convert LiDAR point cloud into 2-bin histogram over 256x256 grid
		"""

		def splat_points(point_cloud):
			# 256 x 256 grid
			pixels_per_meter = 4
			hist_max_per_pixel = 5
			# x_meters_max = 28
			# y_meters_max = 28
			xbins = np.linspace(
				- lidar_range[3],
				lidar_range[2],
				(lidar_range[2]+lidar_range[3])* pixels_per_meter + 1,
			)
			ybins = np.linspace(-lidar_range[0], lidar_range[1], (lidar_range[0]+lidar_range[1]) * pixels_per_meter + 1)
			hist = np.histogramdd(point_cloud[..., :2], bins=(xbins, ybins))[0]
			hist[hist > hist_max_per_pixel] = hist_max_per_pixel
			overhead_splat = hist / hist_max_per_pixel
			return overhead_splat

		below = lidar[lidar[..., 2] <= -1.45]
		above = lidar[lidar[..., 2] > -1.45]
		below_features = splat_points(below)
		above_features = splat_points(above)
		total_features = below_features + above_features
		features = np.stack([below_features, above_features, total_features], axis=-1)
		features = np.transpose(features, (2, 0, 1)).astype(np.float32)
		return features

	def collate_batch_infer_perception(self, car_data: list, rsu_data: list) -> dict:
		'''
		Re-collate a batch
		'''

		output_dict = {
            "lidar_pose": [],
            "voxel_features": [],
            "voxel_num_points": [],
            "voxel_coords": [],
            "lidar_original": [],
            "detmap_pose": [],
            "record_len": [],
			"target": [],
		}
		
		count = 0
		for j in range(len(car_data)):
			output_dict["record_len"].append(len(car_data)+len(rsu_data))
			output_dict["target"].append(car_data[j]['target_point'].unsqueeze(0).float())

			# Set j-th car as the ego-car.
			output_dict["lidar_original"].append(torch.from_numpy(car_data[j]['lidar_original']).unsqueeze(0))

			output_dict["lidar_pose"].append(torch.from_numpy(car_data[j]['lidar_pose']).unsqueeze(0).cuda().float())
			output_dict["detmap_pose"].append(torch.from_numpy(car_data[j]['detmap_pose']).unsqueeze(0).cuda().float())
			count += 1
			for i in range(len(car_data)):
				if i==j:
					continue
				output_dict["lidar_original"].append(torch.from_numpy(car_data[i]['lidar_original']).unsqueeze(0))
				output_dict["lidar_pose"].append(torch.from_numpy(car_data[i]['lidar_pose']).unsqueeze(0).cuda().float())
				output_dict["detmap_pose"].append(torch.from_numpy(car_data[i]['detmap_pose']).unsqueeze(0).cuda().float())
				count += 1
		for i in range(len(rsu_data)):
			# 检查 rsu_data[i] 是否为空字典
			if rsu_data[i] and 'lidar_original' in rsu_data[i]:
				output_dict["lidar_original"].append(torch.from_numpy(rsu_data[i]['lidar_original']).unsqueeze(0))
				output_dict["lidar_pose"].append(torch.from_numpy(rsu_data[i]['lidar_pose']).unsqueeze(0).cuda().float())
				output_dict["detmap_pose"].append(torch.from_numpy(rsu_data[i]['detmap_pose']).unsqueeze(0).cuda().float())
			else:
				# 如果是空字典，添加占位符数据
				# 创建一个空的 lidar_original 张量
				empty_lidar = np.zeros((3, 224, 224), dtype=np.float32)
				output_dict["lidar_original"].append(torch.from_numpy(empty_lidar).unsqueeze(0))
				# 创建一个默认的 pose
				default_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)
				output_dict["lidar_pose"].append(torch.from_numpy(default_pose).unsqueeze(0).cuda().float())
				output_dict["detmap_pose"].append(torch.from_numpy(default_pose).unsqueeze(0).cuda().float())
			count += 1
		for key in ["target", "lidar_pose", "detmap_pose" , "lidar_original"]:  # 
			output_dict[key] = torch.cat(output_dict[key], dim=0)
		
		output_dict["record_len"] = torch.from_numpy(np.array(output_dict["record_len"]))

		return output_dict
