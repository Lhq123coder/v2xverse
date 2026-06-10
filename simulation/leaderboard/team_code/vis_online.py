"""
Online BEV visualization for V2X perception results.
Radar-ring style: bright concentric circles + red detection boxes.
"""

import numpy as np
import cv2
import math


class CanvasBEV:
    """BEV canvas with bright radar-ring visualization."""

    def __init__(self, canvas_shape, canvas_x_range, canvas_y_range, left_hand=True):
        self.canvas_shape = canvas_shape  # (H, W)
        self.canvas_x_range = canvas_x_range
        self.canvas_y_range = canvas_y_range
        self.left_hand = left_hand
        self.canvas = np.zeros((canvas_shape[0], canvas_shape[1], 3), dtype=np.uint8)

        # meters per pixel (should be equal for circular rings)
        self.scale_x = (canvas_x_range[1] - canvas_x_range[0]) / canvas_shape[0]
        self.scale_y = (canvas_y_range[1] - canvas_y_range[0]) / canvas_shape[1]

    # ---- coordinate helpers ----

    def world_to_pixel(self, x, y):
        """World (x,y) → pixel (row, col)."""
        if self.left_hand:
            y = -y
        h, w = self.canvas_shape
        xr, yr = self.canvas_x_range, self.canvas_y_range
        row = int((x - xr[0]) / (xr[1] - xr[0]) * h)
        col = int((y - yr[0]) / (yr[1] - yr[0]) * w)
        return row, col

    def world_to_pixel_array(self, xy):
        """World coords (N,2) → pixel coords (N,2) + valid mask."""
        xy = np.copy(xy)
        x, y = xy[:, 0], xy[:, 1]
        if self.left_hand:
            y = -y
        h, w = self.canvas_shape
        xr, yr = self.canvas_x_range, self.canvas_y_range
        valid = (x > xr[0]) & (x < xr[1]) & (y > yr[0]) & (y < yr[1])
        row = np.clip((x - xr[0]) / (xr[1] - xr[0]) * h, 0, h - 1).astype(np.int32)
        col = np.clip((y - yr[0]) / (yr[1] - yr[0]) * w, 0, w - 1).astype(np.int32)
        return np.stack([row, col], axis=1), valid

    # ---- drawing primitives ----

    def draw_background(self):
        self.canvas[:] = (10, 10, 12)

    def draw_grid(self):
        """Light grid every 10 m."""
        h, w = self.canvas_shape
        xr, yr = self.canvas_x_range, self.canvas_y_range
        color = (30, 30, 38)

        for v in np.arange(math.ceil(xr[0] / 10) * 10, xr[1], 10):
            r, _ = self.world_to_pixel(v, 0)
            if 0 <= r < h:
                cv2.line(self.canvas, (0, r), (w - 1, r), color, 1)
        for v in np.arange(math.ceil(yr[0] / 10) * 10, yr[1], 10):
            _, c = self.world_to_pixel(0, v)
            if 0 <= c < w:
                cv2.line(self.canvas, (c, 0), (c, h - 1), color, 1)

    def draw_radar_rings(self, ego_pos, max_radius_m=70, step_m=10):
        """Bright concentric radar rings with distance labels."""
        ego_r, ego_c = self.world_to_pixel(ego_pos[0], ego_pos[1])
        h = self.canvas_shape[0]
        # use average scale for radius in pixels
        scale = (self.scale_x + self.scale_y) / 2.0

        # --- sweep lines (8 directions, thin) ---
        for angle_deg in range(0, 360, 45):
            angle = math.radians(angle_deg)
            dx_px = int(max_radius_m / self.scale_y * math.cos(angle))
            dy_px = int(max_radius_m / self.scale_x * math.sin(angle))
            cv2.line(self.canvas, (ego_c, ego_r),
                     (ego_c + dx_px, ego_r - dy_px),
                     (35, 35, 45), 1, cv2.LINE_AA)

        # --- concentric rings ---
        ring_color = (90, 90, 105)       # bright enough to see clearly
        ring_color_outer = (55, 55, 68)
        label_color = (140, 140, 165)

        for dist_m in range(step_m, max_radius_m + 1, step_m):
            r_px = int(dist_m / scale)
            if r_px < 5:
                continue

            # outer rings slightly dimmer
            t = dist_m / max_radius_m
            c = tuple(int(ring_color[j] * (1 - t) + ring_color_outer[j] * t)
                      for j in range(3))
            cv2.circle(self.canvas, (ego_c, ego_r), r_px, c, 1, cv2.LINE_AA)

            # distance label (top of ring)
            ly = ego_r - r_px
            if 12 < ly < h - 5:
                cv2.putText(self.canvas, f"{dist_m}m",
                            (ego_c + 5, ly - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            label_color, 1, cv2.LINE_AA)

    def draw_points(self, pts_xy, downsample=4, radius=1, color=(150, 150, 155)):
        """Draw point cloud dots."""
        px, valid = self.world_to_pixel_array(pts_xy)
        pts = px[valid][::downsample]
        for p in pts:
            cv2.circle(self.canvas, (p[1], p[0]), radius, color, -1, cv2.LINE_AA)

    def _corners_to_pixels(self, corners_4x2):
        """Convert 4 world corners → list of (col, row) for cv2 drawing."""
        px, _ = self.world_to_pixel_array(corners_4x2)
        return [(int(p[1]), int(p[0])) for p in px]

    def draw_detection_box(self, corners_4x2, color=(0, 0, 255), thickness=2):
        """Draw a RED detection box: semi-transparent fill + solid border."""
        pts = self._corners_to_pixels(corners_4x2)
        if len(pts) < 4:
            return
        arr = np.array(pts, dtype=np.int32)

        # semi-transparent fill
        overlay = self.canvas.copy()
        cv2.fillPoly(overlay, [arr], color)
        self.canvas = cv2.addWeighted(overlay, 0.30, self.canvas, 0.70, 0)

        # solid border
        cv2.polylines(self.canvas, [arr], True, color, thickness, cv2.LINE_AA)

        # heading arrow (front edge midpoint → rear edge midpoint)
        front = ((pts[1][0] + pts[2][0]) // 2, (pts[1][1] + pts[2][1]) // 2)
        rear  = ((pts[0][0] + pts[3][0]) // 2, (pts[0][1] + pts[3][1]) // 2)
        cv2.arrowedLine(self.canvas, rear, front, color, max(thickness - 1, 1),
                         tipLength=0.35)

    def draw_gt_box(self, corners_4x2, color=(0, 200, 0), thickness=2):
        """Draw a GT box (green outline only)."""
        pts = self._corners_to_pixels(corners_4x2)
        if len(pts) < 4:
            return
        cv2.polylines(self.canvas, [np.array(pts)], True, color, thickness, cv2.LINE_AA)

    def draw_vehicle_box(self, center, yaw, size=(4.5, 2.0),
                         color=(255, 180, 0), thickness=2):
        """Draw a rotated vehicle box."""
        x, y = center
        l, w = size
        if self.left_hand:
            yaw = -yaw
        cy, sy = math.cos(yaw), math.sin(yaw)
        corners = np.array([
            [x + (-l/2)*cy - (-w/2)*sy, y + (-l/2)*sy + (-w/2)*cy],
            [x + ( l/2)*cy - (-w/2)*sy, y + ( l/2)*sy + (-w/2)*cy],
            [x + ( l/2)*cy - ( w/2)*sy, y + ( l/2)*sy + ( w/2)*cy],
            [x + (-l/2)*cy - ( w/2)*sy, y + (-l/2)*sy + ( w/2)*cy],
        ])
        pts = self._corners_to_pixels(corners)
        arr = np.array(pts, dtype=np.int32)
        cv2.polylines(self.canvas, [arr], True, color, thickness, cv2.LINE_AA)
        # heading arrow
        front = ((pts[1][0] + pts[2][0]) // 2, (pts[1][1] + pts[2][1]) // 2)
        rear  = ((pts[0][0] + pts[3][0]) // 2, (pts[0][1] + pts[3][1]) // 2)
        cv2.arrowedLine(self.canvas, rear, front, color, 1, tipLength=0.3)

    def draw_ego(self, ego_pos, ego_yaw, size=(4.5, 2.0)):
        """Draw ego vehicle: filled cyan box + center dot."""
        # filled
        self.draw_vehicle_box(ego_pos, ego_yaw, size=size,
                              color=(220, 240, 0), thickness=2)
        # center dot
        r, c = self.world_to_pixel(ego_pos[0], ego_pos[1])
        cv2.circle(self.canvas, (c, r), 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(self.canvas, (c, r), 5, (0, 0, 0), 1, cv2.LINE_AA)

    def add_text(self, text, pos, color=(200, 200, 200), scale=0.5, thick=1):
        cv2.putText(self.canvas, text, pos,
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ==================== main entry ====================

def visualize(infer_result, pcd, pc_range,
              save_path=None, method='bev', left_hand=True):
    """
    BEV visualization with radar rings + red detection boxes.

    Args:
        infer_result: dict with
            pred_box_tensor  (N,8,3)
            gt_box_tensor    (N,8,3)
            cav_positions    (M,2)
            cav_yaws         (M,)
            ego_yaw          float
            ego_position     (2,)
        pcd:  (N, >=2) point cloud
        pc_range: [xmin,ymin,zmin,xmax,ymax,zmax]
        save_path: optional output path
        method: only 'bev'
        left_hand: coordinate convention

    Returns:
        image (H,W,3) uint8
    """
    if method != 'bev':
        raise NotImplementedError

    x_min, y_min, _, x_max, y_max, _ = pc_range
    span_x = x_max - x_min
    span_y = y_max - y_min

    # --- canvas size: keep equal scale so circles stay circular ---
    base_px = 800
    if span_x >= span_y:
        H = base_px
        W = max(int(base_px * span_y / span_x), 200)
    else:
        W = base_px
        H = max(int(base_px * span_x / span_y), 200)

    canvas = CanvasBEV(
        canvas_shape=(H, W),
        canvas_x_range=(x_min, x_max),
        canvas_y_range=(y_min, y_max),
        left_hand=left_hand,
    )

    # --- ego ---
    ego_position = infer_result.get('ego_position', None)
    ego_yaw = infer_result.get('ego_yaw', 0.0)
    if ego_position is not None:
        ego_pos = (ego_position.cpu().numpy()
                   if hasattr(ego_position, 'cpu') else np.asarray(ego_position))
        ego_yaw_val = (float(ego_yaw) if isinstance(ego_yaw, (int, float))
                       else float(ego_yaw))
    else:
        ego_pos = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2])
        ego_yaw_val = 0.0

    # --- layers (back → front) ---
    canvas.draw_background()
    canvas.draw_grid()

    max_range = max(span_x, span_y) / 2
    canvas.draw_radar_rings(ego_pos, max_radius_m=int(max_range * 0.95), step_m=10)

    # point cloud
    pcd_np = pcd.cpu().numpy() if hasattr(pcd, 'cpu') else np.asarray(pcd)
    canvas.draw_points(pcd_np[:, :2], downsample=4, radius=1,
                       color=(140, 140, 148))

    # GT boxes — green
    gt = infer_result.get('gt_box_tensor', None)
    if gt is not None:
        gt_np = gt.cpu().numpy() if hasattr(gt, 'cpu') else np.asarray(gt)
        for i in range(len(gt_np)):
            canvas.draw_gt_box(gt_np[i][:4, :2], color=(0, 200, 0), thickness=2)

    # Predicted boxes — RED filled
    pred = infer_result.get('pred_box_tensor', None)
    if pred is not None:
        pred_np = pred.cpu().numpy() if hasattr(pred, 'cpu') else np.asarray(pred)
        for i in range(len(pred_np)):
            canvas.draw_detection_box(
                pred_np[i][:4, :2],
                color=(0, 0, 255),      # BGR red
                thickness=2)

    # CAV vehicles — orange
    cav_pos = infer_result.get('cav_positions', None)
    cav_yaw = infer_result.get('cav_yaws', None)
    if cav_pos is not None and len(cav_pos) > 0:
        cp = cav_pos.cpu().numpy() if hasattr(cav_pos, 'cpu') else np.asarray(cav_pos)
        cy = cav_yaw.cpu().numpy() if hasattr(cav_yaw, 'cpu') else np.asarray(cav_yaw)
        for i in range(len(cp)):
            canvas.draw_vehicle_box(cp[i], float(cy[i]),
                                    color=(0, 160, 255), thickness=2)

    # Ego — cyan
    if ego_position is not None:
        canvas.draw_ego(ego_pos, ego_yaw_val)

    # legend
    canvas.add_text("Ego",  (10, 22),  (0, 255, 200), 0.50, 1)
    canvas.add_text("Pred", (10, 44),  (0, 0, 255),   0.50, 1)
    canvas.add_text("GT",   (10, 66),  (0, 200, 0),   0.50, 1)
    canvas.add_text("CAV",  (10, 88),  (0, 160, 255), 0.50, 1)

    if save_path is not None:
        cv2.imwrite(save_path, canvas.canvas)

    return canvas.canvas
