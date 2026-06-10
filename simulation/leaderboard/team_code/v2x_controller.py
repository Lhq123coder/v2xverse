import numpy as np
from collections import deque
from team_code.render_v2x import render, render_self_car

class PIDController(object):
    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20):
        self._K_P = K_P
        self._K_I = K_I
        self._K_D = K_D

        self._window = deque([0 for _ in range(n)], maxlen=n)
        self._max = 0.0
        self._min = 0.0

    def step(self, error):
        self._window.append(error)
        self._max = max(self._max, abs(error))
        self._min = -abs(self._max)

        if len(self._window) >= 2:
            integral = np.mean(self._window)
            derivative = self._window[-1] - self._window[-2]
        else:
            integral = 0.0
            derivative = 0.0

        return self._K_P * error + self._K_I * integral + self._K_D * derivative

def downsample_waypoints(waypoints, precision=0.2):
    """
    waypoints: [float lits], 10 * 2, m
    """
    downsampled_waypoints = []
    downsampled_waypoints.append(np.array([0, 0]))
    last_waypoint = np.array([0.0, 0.0])
    for i in range(10):
        now_waypoint = waypoints[i]
        dis = np.linalg.norm(now_waypoint - last_waypoint)
        if dis > precision:
            interval = int(dis / precision)
            move_vector = (now_waypoint - last_waypoint) / (interval + 1)
            for j in range(interval):
                downsampled_waypoints.append(last_waypoint + move_vector * (j + 1))
        downsampled_waypoints.append(now_waypoint)
        last_waypoint = now_waypoint
    return downsampled_waypoints

def collision_detections(map1, map2, threshold=0.04):
    """
    map1: rendered surround vehicles
    map2: self-car
    """
    assert map1.shape == map2.shape
    overlap_map = (map1 > 0.01) & (map2 > 0.01)
    ratio = float(np.sum(overlap_map)) / np.sum(map2 > 0)
    ratio2 = float(np.sum(overlap_map)) / np.sum(map1 > 0)
    if ratio < threshold:
        return True
    else:
        return False

def get_max_safe_distance(meta_data, downsampled_waypoints, t, collision_buffer, threshold):
    surround_map = render(meta_data.reshape(20, 20, 7), t=t)[0][:100, 40:140]
    if np.sum(surround_map) < 1:
        return np.linalg.norm(downsampled_waypoints[-3])
    # need to render self-car map
    hero_bounding_box = np.array([2.45, 1.0]) + collision_buffer
    safe_distance = 0.0
    for i in range(len(downsampled_waypoints) - 2):
        aim = (downsampled_waypoints[i + 1] + downsampled_waypoints[i + 2]) / 2.0
        loc = downsampled_waypoints[i]
        ori = aim - loc
        self_car_map = render_self_car(loc=loc, ori=ori, box=hero_bounding_box)[
            :100, 40:140
        ]
        if collision_detections(surround_map, self_car_map, threshold) is False:
            break
        safe_distance = max(safe_distance, np.linalg.norm(loc))
    return safe_distance

class V2X_Controller(object):
    def __init__(self, config):
        # 初始化转向PID控制器
        # 这些参数决定了车辆在纠正方向偏差时的响应速度和稳定性。
        self.turn_controller = PIDController(
            K_P=config['turn_KP'], 
            K_I=config['turn_KI'], 
            K_D=config['turn_KD'], 
            n=config['turn_n']
        )
        # 初始化速度PID控制器
        # 这些参数决定了车辆在加速和减速时的平顺性和响应性。
        self.speed_controller = PIDController(
            K_P=config['speed_KP'],
            K_I=config['speed_KI'],
            K_D=config['speed_KD'],
            n=config['speed_n'],
        )
        # 其他配置和状态变量
        # 设置一个碰撞缓冲区域。在进行碰撞检测时，会将车辆的实际尺寸加上这个缓冲值，使得决策更加保守和安全。
        self.collision_buffer = np.array(config['collision_buffer'])
        self.config = config
        # 设置碰撞检测的阈值，用于判断多大程度的重叠才算作碰撞。
        self.detect_threshold = config['detect_threshold']
        # 初始化一个计数器，用来记录车辆连续处于停止状态（或极低速状态）的时间步数。这个变量是用来检测车辆是否被卡住了。
        self.stop_steps = 0
        # 当系统检测到车辆卡住时，会启动一个“强制前进”模式，这个变量就用来记录该模式剩余的持续时间。
        self.forced_forward_steps = 0

        self.red_light_steps = 0
        self.block_red_light = 0

        self.block_stop_sign_distance = (
            0  # it means in 30m, stop sign will not take effect again
        )
        self.stop_sign_trigger_times = 0

    def run_step(
        self, route_info, meta_data=None
    ):
        """
        Currently, we generate the desired speed according to predicted waypoints only!
        In the next step, we need to consider the GLOBAL speed to finish the route in time.

        route_info: {
            'speed': float, m/s, current speed,
            'waypoints': [float list], 10 * 2, m,
            'target':
            'route_length': m,
            'route_time': s,
            'drive_length': m,
            'drive_time': s
        }
        meta_data: 20 * 20 * 7, 周围车辆 BEV 感知数据
        """
        speed = route_info['speed']
        # 获取规划器给出的未来路径点（一个包含多个 [x, y] 坐标的列表），并将其转换为 numpy 数组以便于进行数学计算。这些坐标是相对于车辆当前位置和朝向的。
        waypoints = np.array(route_info['waypoints'])

        # 这是一个检测车辆是否卡住的机制。
        if speed < 0.2:
            self.stop_steps += 1
        else:
            self.stop_steps = max(0, self.stop_steps - 10)

        # 其实就是全局规划器的下一个点
        aim = route_info['target']
        # 计算一个近期目标点。这里取了路径点列表的倒数第一个和倒数第二个点的平均位置，这通常代表了车辆前方不远处路径的走向。
        aim_wp = (waypoints[-2] + waypoints[-1]) / 2.0
        theta_tg = np.arctan2(aim[0], aim[1]+0.0000001)
        
        angle_tg = np.sign(theta_tg) * (180 - np.abs(np.degrees(theta_tg))) / 90
        angle_wp = np.degrees(np.pi / 2 - np.arctan2(aim_wp[1], aim_wp[0]+0.0000005)) / 90

        weight = 1
        angle = angle_wp * (1-weight) + angle_tg * weight
        if speed < 0.01:
            angle = 0
        # print(waypoints, aim, theta_, angle)
        steer = self.turn_controller.step(angle)
        steer = np.clip(steer, -1.0, 1.0)

        # 初始化刹车状态
        brake = False

        # 检查route_info中是否有行人检测信息
        has_pedestrian = False
        if route_info.get('should_brake', 0) == 1:
            has_pedestrian = True
        elif route_info.get('is_pedestrian_present', []) and len(route_info.get('is_pedestrian_present', [])) > 0:
            has_pedestrian = True

        # ========== 障碍物检测和安全速度计算 ==========
        # 如果route_info中检测到行人但没有meta_data，直接刹车
        if has_pedestrian and meta_data is None:
            brake = True
            desired_speed = 0.0
            safe_dis = 0.0
            # 紧急刹车：强制设置更激进的速度控制
            speed = route_info.get('speed', 0)
            if speed > 0.5:
                # 当速度高于0.5时，强制重置throttle和brake
                brake = True
                desired_speed = 0.0
        # 如果提供了meta_data，进行完整的障碍物检测
        elif meta_data is not None:
            # 对waypoints进行降采样，得到更密集的路径点
            downsampled_waypoints = downsample_waypoints(waypoints)
            
            # 计算不同时间点的安全距离
            d_0 = get_max_safe_distance(
                meta_data,
                downsampled_waypoints,
                t=0,
                collision_buffer=self.collision_buffer,
                threshold=self.detect_threshold,
            )
            d_05 = get_max_safe_distance(
                meta_data,
                downsampled_waypoints,
                t=0.5,
                collision_buffer=self.collision_buffer,
                threshold=self.detect_threshold,
            )
            d_075 = get_max_safe_distance(
                meta_data,
                downsampled_waypoints,
                t=0.75,
                collision_buffer=self.collision_buffer,
                threshold=self.detect_threshold,
            )
            d_1 = get_max_safe_distance(
                meta_data,
                downsampled_waypoints,
                t=1,
                collision_buffer=self.collision_buffer,
                threshold=self.detect_threshold,
            )
            d_15 = get_max_safe_distance(
                meta_data,
                downsampled_waypoints,
                t=1.5,
                collision_buffer=self.collision_buffer,
                threshold=self.detect_threshold,
            )
            d_2 = get_max_safe_distance(
                meta_data,
                downsampled_waypoints,
                t=2,
                collision_buffer=self.collision_buffer,
                threshold=self.detect_threshold,
            )

            d_05 = min(d_0, d_05, d_075)
            d_1 = min(d_05, d_075, d_15, d_2)

            safe_dis = min(d_05, d_1)
            d_0 = max(0, d_0 - 2.0)
            d_05 = max(0, d_05 - 2.0)
            d_1 = max(0, d_1 - 2.0)

            # 根据安全距离计算期望速度
            if d_0 < max(3, speed):
                brake = True
                desired_speed = 0.0
            else:
                desired_speed = max(
                    0,
                    min(
                        4 * d_05 - speed - max(0, speed - 2.5),
                        self.config['max_speed'],
                        2 * d_1 - 0.5 * speed - max(0, speed - 2.5),
                    ),
                )
                if desired_speed < 0:
                    desired_speed = 0.0
            
            # 如果检测到前方有障碍物且距离很近，则刹车
            if brake:
                desired_speed = 0.0
        else:
            # 原始的速度计算逻辑（没有障碍物检测时）
            displacement = np.linalg.norm(waypoints, ord=2, axis=1)
            # 基础估算：用 waypoints 间距均值
            base_speed = np.mean(np.diff(displacement)[:8]) * 5 * self.config['max_speed'] / 5
            # 备选估算：用总位移推算（10个 waypoint 覆盖约 2 秒）
            displacement_speed = displacement[-1] / 2.0
            # 当前方无障碍物且无行人时（V2X 感知已确认安全），
            # 用 max_speed 作为上限避免模型前几帧 waypoints 不稳定导致误刹车
            if not has_pedestrian:
                desired_speed = max(base_speed, displacement_speed, self.config['max_speed'] * 0.7)
            else:
                desired_speed = max(base_speed, displacement_speed)
            desired_speed = min(desired_speed, self.config['max_speed'])
            safe_dis = -1.0
        # ========== 障碍物检测结束 ==========

        # 紧急刹车：强制 throttle 为 0
        if has_pedestrian and meta_data is None:
            throttle = 0.0
            brake = True
        else:
            delta = np.clip(desired_speed - speed, 0.0, self.config['clip_delta'])
            throttle = self.speed_controller.step(delta)
            throttle = np.clip(throttle, 0.0, self.config['max_throttle'])

            if speed > desired_speed * self.config['brake_ratio']:
                brake = True

        # stop for too long, force to forward
        if self.stop_steps > 100:
            self.forced_forward_steps = 12
            self.stop_steps = 0
        if self.forced_forward_steps > 0:
            throttle = 0.8
            brake = False
            self.forced_forward_steps -= 1


        meta_info_1 = "speed: %.2f, target_speed: %.2f, angle: %.2f, [%.2f, %.2f, %.2f, %.2f, %.2f]" % (
            speed,
            desired_speed, angle,
            self.turn_controller._window[0], self.turn_controller._window[1], self.turn_controller._window[2], self.turn_controller._window[3], self.turn_controller._window[4]
        )
        meta_info_2 = "stop_steps:%d, safe_dis:%.2f" % (
            self.stop_steps, safe_dis
        )
        meta_info = {
            1: meta_info_1,
            2: meta_info_2,
        }
        # print("<!------------------------------->")
        print(f"目标速度: {desired_speed}")
        print(f"当前速度: {speed}")
        # print("##################################")
        return steer, throttle, brake, meta_info
