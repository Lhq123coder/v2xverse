from matplotlib import pyplot as plt
import numpy as np
import copy
import torch
import cv2

from opencood.tools.inference_utils import get_cav_box
import opencood.visualization.simple_plot3d.canvas_3d as canvas_3d
import opencood.visualization.simple_plot3d.canvas_bev as canvas_bev

def filter_infer_result_to_single_idx(infer_result, idx):
    """Filter infer_result to only contain the prediction at the given index."""
    filtered = copy.deepcopy(infer_result)

    for attrib in ['pred_box_tensor', 'pred_score', 'gt_box_tensor', 'score_tensor', 'pred_score']:
        if attrib in filtered and filtered[attrib] is not None:
            if isinstance(filtered[attrib], torch.Tensor):
                if filtered[attrib].shape[0] > idx:
                    filtered[attrib] = filtered[attrib][idx:idx+1].clone()
                else:
                    filtered[attrib] = None
            elif isinstance(filtered[attrib], list):
                # For list format (multi-class)
                new_list = []
                for item in filtered[attrib]:
                    if item is not None and item.shape[0] > idx:
                        new_list.append(item[idx:idx+1].clone())
                    else:
                        new_list.append(None)
                filtered[attrib] = new_list
    return filtered

def transform_to_agent_frame(pcd, pred_box, ego_yaw, ego_position):
    """
    Transform point cloud and boxes to agent's local coordinate system.
    The agent's position becomes origin, and heading becomes the reference direction.
    """
    # Translation: subtract agent position
    pcd_transformed = pcd.copy()
    if pcd_transformed.shape[1] >= 3:
        pcd_transformed[:, :2] -= ego_position[:2]

    # Rotation: rotate by -ego_yaw to align agent's heading with x-axis
    cos_yaw = np.cos(-ego_yaw)
    sin_yaw = np.sin(-ego_yaw)
    rotation_matrix = np.array([[cos_yaw, -sin_yaw],
                                 [sin_yaw, cos_yaw]])

    # Rotate point cloud x,y
    if pcd_transformed.shape[1] >= 3:
        xy_transformed = pcd_transformed[:, :2] @ rotation_matrix.T
        pcd_transformed[:, :2] = xy_transformed

    # Transform boxes (N, 8, 3) - only transform x,y coordinates of each corner
    pred_box_transformed = None
    if pred_box is not None:
        pred_box_np = pred_box.cpu().numpy()
        if len(pred_box_np.shape) == 3 and pred_box_np.shape[2] >= 2:
            # boxes shape: (N, 8, 3) where 8 corners, 3 coords (x, y, z)
            # Transform x,y of all corners
            box_xy = pred_box_np[:, :, :2].reshape(-1, 2)  # (N*8, 2)

            # Translate
            box_xy -= ego_position[:2]
            # Rotate
            box_xy = box_xy @ rotation_matrix.T

            # Reshape back and convert to torch
            box_xy = box_xy.reshape(pred_box_np.shape[0], pred_box_np.shape[1], 2)
            pred_box_transformed = torch.from_numpy(np.concatenate([box_xy, pred_box_np[:, :, 2:]], axis=2))

    return pcd_transformed, pred_box_transformed

def visualize(infer_result, pcd, pc_range, save_path, method='bev', left_hand=False, pred_color=None):
        """
        Visualize the prediction, ground truth with point cloud together.
        They may be flipped in y axis. Since carla is left hand coordinate, while kitti is right hand.

        Parameters
        ----------
        infer_result:
            pred_box_tensor : torch.Tensor
                (N, 8, 3) prediction.

            gt_tensor : torch.Tensor
                (N, 8, 3) groundtruth bbx
            
            uncertainty_tensor : optional, torch.Tensor
                (N, ?)

            lidar_agent_record: optional, torch.Tensor
                (N_agnet, )

        # 点云地图
        pcd : torch.Tensor
            PointCloud, (N, 4).

        # 点云范围
        pc_range : list
            [xmin, ymin, zmin, xmax, ymax, zmax]

        save_path : str
            Save the visualization results to given path.

        dataset : BaseDataset
            opencood dataset object.

        method: str, 'bev' or '3d' or 'first_person'

        """
        # 如果是第一人称视图，使用默认尺寸。
        result = None

        if method == "first_person":
            plt.figure()
        else:
            plt.figure(figsize=[(pc_range[3]-pc_range[0])/10, (pc_range[4]-pc_range[1])/10])

        pc_range = [int(i) for i in pc_range]
        # 处理 pcd 可能是 numpy 数组或 torch tensor 的情况
        if isinstance(pcd, np.ndarray):
            pcd_np = pcd
        else:
            pcd_np = pcd.cpu().numpy()
        # 确保 pcd_np 是 2D 数组 (N, 3) 或 (N, 4)
        if pcd_np.ndim == 1 or pcd_np.shape[1] < 3:
            # 返回空图像避免崩溃
            return np.zeros((100, 100, 3), dtype=np.uint8)
        # 处理 infer_result 中的属性，确保格式一致。将可能的多类列表格式（例如 [tensor, tensor, ...]）转换为单一张量。
        attrib_list = ['pred_box_tensor', 'pred_score', 'gt_box_tensor', 'score_tensor']
        for attrib in attrib_list:
            if attrib in infer_result:  #  检查属性是否存在
                if isinstance(infer_result[attrib], list):  # 如果属性是一个列表（例如多类预测结果）。
                    infer_result_tensor = []
                    for i in range(len(infer_result[attrib])):  # 遍历列表中的每个元素。
                        if infer_result[attrib][i] is not None:
                            infer_result_tensor.append(infer_result[attrib][i]) # 添加
                    if len(infer_result_tensor)>0:
                        infer_result[attrib] = torch.cat(infer_result_tensor, dim=0) # 沿着第 0 维拼接张量。
                    else:
                        infer_result[attrib] = None
        # 取预测框和地面真值框。
        pred_box_tensor = infer_result.get("pred_box_tensor", None)
        gt_box_tensor = infer_result.get("gt_box_tensor", None)

        # 如果有 ego_yaw 和 ego_position，进行坐标变换到智能体局部坐标系
        ego_yaw = infer_result.get("ego_yaw", None)
        ego_position = infer_result.get("ego_position", None)
        if ego_yaw is not None and ego_position is not None:
            # 将点云和检测框变换到智能体局部坐标系
            pcd_np, pred_box_tensor = transform_to_agent_frame(
                pcd_np,
                pred_box_tensor,
                ego_yaw,
                ego_position
            )
            # GT box 也需要变换（如果有的话）
            if gt_box_tensor is not None:
                _, gt_box_tensor = transform_to_agent_frame(
                    pcd_np,
                    gt_box_tensor,
                    ego_yaw,
                    ego_position
                )

        if pred_box_tensor is not None:
            pred_box_np = pred_box_tensor.cpu().numpy()

            # 获取检测来源标签（Ego, CAV_0, CAV_1等）
            agent_label = infer_result.get("agent_label", None)

            # 生成标签：来源 + 置信度分数
            pred_name = []
            score = infer_result.get("score_tensor", None)
            if score is None:
                score = infer_result.get("pred_score", None)

            if score is not None:
                score_np = score.cpu().numpy()
                if agent_label is not None:
                    pred_name = [f'{agent_label}:{score_np[i]:.2f}' for i in range(score_np.shape[0])]
                else:
                    pred_name = [f'score:{score_np[i]:.3f}' for i in range(score_np.shape[0])]
            else:
                if agent_label is not None:
                    pred_name = [agent_label] * pred_box_np.shape[0]
                else:
                    pred_name = ['pred'] * pred_box_np.shape[0]

            #  处理不确定性数据（如果存在）
            uncertainty = infer_result.get("uncertainty_tensor", None)
            uncertainty_strs = None
            if uncertainty is not None:
                uncertainty_np = uncertainty.cpu().numpy()
                uncertainty_np = np.exp(uncertainty_np)
                d_a_square = 1.6**2 + 3.9**2

                if uncertainty_np.shape[1] == 3:
                    uncertainty_np[:,:2] *= d_a_square
                    uncertainty_np = np.sqrt(uncertainty_np)
                    # yaw angle is in radian, it's the same in g2o SE2's setting.

                    uncertainty_strs = [f'x_u:{uncertainty_np[i,0]:.3f} y_u:{uncertainty_np[i,1]:.3f} a_u:{uncertainty_np[i,2]:.3f}' \
                                    for i in range(uncertainty_np.shape[0])]

                elif uncertainty_np.shape[1] == 2:
                    uncertainty_np[:,:2] *= d_a_square
                    uncertainty_np = np.sqrt(uncertainty_np) # yaw angle is in radian

                    uncertainty_strs = [f'x_u:{uncertainty_np[i,0]:.3f} y_u:{uncertainty_np[i,1]:3f}' \
                                    for i in range(uncertainty_np.shape[0])]

                elif uncertainty_np.shape[1] == 7:
                    uncertainty_np[:,:2] *= d_a_square
                    uncertainty_np = np.sqrt(uncertainty_np) # yaw angle is in radian

                    uncertainty_strs = [f'x_u:{uncertainty_np[i,0]:.3f} y_u:{uncertainty_np[i,1]:3f} a_u:{uncertainty_np[i,6]:3f}' \
                                    for i in range(uncertainty_np.shape[0])]

                # 如果同时有分数和不确定性，结合显示
                if score is not None and uncertainty_strs is not None:
                    score_np = score.cpu().numpy()
                    pred_name = [f'score:{score_np[i]:.3f} {uncertainty_strs[i]}' for i in range(score_np.shape[0])]                    

        if gt_box_tensor is not None:
            gt_box_np = gt_box_tensor.cpu().numpy()
            gt_name = ['gt'] * gt_box_np.shape[0]

        # 定义三种绘制模式：仅地面真值、仅预测、两者结合。
        mode = 'gt+pred'

        canvas_list = []    # 存储画布对象。
        
        canvas = canvas_bev.Canvas_BEV_heading_right(canvas_shape=((pc_range[4]-pc_range[1])*10, (pc_range[3]-pc_range[0])*10),
                                        canvas_x_range=(pc_range[0], pc_range[3]), 
                                        canvas_y_range=(pc_range[1], pc_range[4]),
                                        left_hand=left_hand) 

        canvas_xy, valid_mask = canvas.get_canvas_coords(pcd_np) # Get Canvas Coords
        canvas.draw_canvas_points(canvas_xy[valid_mask]) # Only draw valid points

        if gt_box_tensor is not None:
            canvas.draw_boxes(gt_box_np,colors=(0,255,0))  #  , texts=gt_name
        if pred_box_tensor is not None:
            if pred_color is not None:
                canvas.draw_boxes(pred_box_np, colors=pred_color, texts=pred_name)
            else:
                canvas.draw_boxes(pred_box_np, colors=(255,0,0), texts=pred_name)

        # heterogeneous
        lidar_agent_record = infer_result.get("lidar_agent_record", None)
        cav_box_np = infer_result.get("cav_box_np", None)
        if lidar_agent_record is not None:
            cav_box_np = copy.deepcopy(cav_box_np)
            for i, islidar in enumerate(lidar_agent_record):
                text = ['lidar'] if islidar else ['camera']
                color = (0,191,255) if islidar else (255,185,15)
                canvas.draw_boxes(cav_box_np[i:i+1], colors=color, texts=text)

        canvas_list.append(canvas)


        # 绘制和保存
        ax = plt.subplot()
        ax.imshow(canvas_list[0].canvas)
        ax.set_title('GT with pred', fontsize= 15)
        ax.axis('off')

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path, transparent=False, dpi=500)
        plt.clf()
        plt.close()
        return np.rot90(canvas.canvas, k=1)
