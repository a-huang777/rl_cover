import os

import numpy as np
import gymnasium as gym
from gymnasium import spaces

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib.pyplot as plt


class Config:
    """环境与训练参数配置类 (纯二维版本)"""
    # 环境基础参数
    env_size = 50.0  # 环境边长 50m x 50m
    grid_res = 2.0  # 栅格分辨率 1.0m（单栅格更大，计算量更低）
    grid_size = int(env_size / grid_res)  # 25 x 25 栅格
    max_steps = 2000  # 最大步数

    # 无人机参数
    num_agents = 3
    uav_radius = 0.5  # 无人机碰撞半径
    det_radius = 8.0  # 探测半径（增大扫描范围，降低任务难度）
    safe_radius = 3.0  # 起点安全区半径

    # 运动学边界
    v_max = 2.0  # 最大线速度 m/s
    w_max = np.pi / 4  # 最大角速度 rad/s

    # 障碍物参数
    num_obstacles = 0  # 障碍物数量
    obs_radius_range = [4.0, 4.0]  # 障碍物半径范围
    obs_min_gap = 5.0  # 障碍物边缘之间的最小通行距离

    # 感知参数
    num_lidar_rays = 16  # 激光雷达射线数
    lidar_range = 10.0  # 雷达最大量程
    local_map_size = 10  # 局部覆盖地图维度
    critic_map_channels = 3  # centralized critic 的全局地图通道数

    # 奖励函数系数
    c_step = 0.003  # 步数惩罚（降低，减少后期探索的累积负担）
    c_smooth = 0.02  # 动作平滑惩罚
    c_cov = 0.06  # 有效覆盖奖励（提高，让后期稀疏的新格子依然有足够激励）
    c_overlap = 0.001  # 覆盖重叠惩罚（提高，更强地驱赶 agent 去未覆盖区）
    c_covrate = 1.0  # 覆盖率奖励系数
    c_guidance = 0.3  # 引导点距离差奖励系数（提高，让 agent 更积极追踪引导点）

    # 终止态绝对奖励
    r_col = -2.0  # 碰撞极大惩罚
    r_cov_goal = 2.0  # 覆盖目标达成奖励
    coverage_goal = 0.98  # 覆盖率达到该阈值即任务完成

    # 阶段一：低层 MAPPO 训练用的 per-agent guidance
    guidance_enabled = True
    guidance_reach_dist = 4.0  # 低层认为到达引导点的距离阈值（米）
    guidance_refresh_interval = 40  # 缩短刷新间隔，后期更快切换到新目标
    guidance_min_dist = 6.0  # 缩小间距约束，后期未覆盖区分散时允许引导点更近
    guidance_candidate_top_k = 32  # 缩小候选池，让引导点更集中指向高价值区域
    r_guidance_reach = 0.5  # 到达引导点奖励（提高，激励 agent 完成每个子目标）


class MultiUAVCoverageEnv(gym.Env):
    """多无人机协同覆盖扫描环境 (2D)"""

    def __init__(self, cfg=Config()):
        super(MultiUAVCoverageEnv, self).__init__()
        self.cfg = cfg
        self.n = cfg.num_agents

        # 动作空间: [v, w] 连续动作
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.n, 2), dtype=np.float32)

        # 状态空间维度计算:
        # 自身(5) + 雷达(16) + 队友((n-1)*4) + 局部地图(100) + 引导点特征(2)
        obs_dim = 5 + cfg.num_lidar_rays + (self.n - 1) * 4 + cfg.local_map_size ** 2 + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.n, obs_dim), dtype=np.float32)

        # 环境内部状态变量初始化 (纯二维)
        self.agents_pos = np.zeros((self.n, 2))  # x, y
        self.agents_theta = np.zeros(self.n)
        self.agents_vel = np.zeros((self.n, 2))  # v, w
        self.target_pos = np.zeros(2)
        self.start_pos = np.zeros(2)

        # 障碍物列表与全局覆盖地图
        self.obstacles = []
        self.global_map = np.zeros((self.cfg.grid_size, self.cfg.grid_size), dtype=np.int8)
        self.steps = 0
        self.prev_vel = np.zeros((self.n, 2))  # 用于计算加速度变化（jerk）
        self.current_guidance_points = [None for _ in range(self.n)]
        self.guidance_age = np.zeros(self.n, dtype=np.int32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.global_map.fill(0)

        # 1. 生成起点
        pad = self.cfg.safe_radius + 2.0
        if self.np_random.random() > 0.5:
            self.start_pos = np.array([pad, pad])
        else:
            self.start_pos = np.array([pad, self.cfg.env_size - pad])
        # 保留 target_pos 字段以兼容历史可视化脚本，不参与任务定义
        self.target_pos = self.start_pos.copy()

        # 2. 初始化无人机位置 (二维平面散开)
        for i in range(self.n):
            angle = i * (2 * np.pi / self.n)
            r = 1.0
            self.agents_pos[i, 0] = self.start_pos[0] + r * np.cos(angle)
            self.agents_pos[i, 1] = self.start_pos[1] + r * np.sin(angle)
            self.agents_theta[i] = angle
        self.agents_vel.fill(0.0)
        self.prev_vel = np.zeros((self.n, 2))

        # 3. 静态圆形障碍物生成逻辑 (均匀分布 + 最小间距 + 动态半径)
        self.obstacles = []
        max_retries = 100

        for _ in range(self.cfg.num_obstacles):
            for _ in range(max_retries):
                orad = self.np_random.uniform(self.cfg.obs_radius_range[0], self.cfg.obs_radius_range[1])
                ox = self.np_random.uniform(orad, self.cfg.env_size - orad)
                oy = self.np_random.uniform(orad, self.cfg.env_size - orad)

                valid_position = True

                dist_to_start = np.hypot(ox - self.start_pos[0], oy - self.start_pos[1])
                min_req_dist = self.cfg.safe_radius + orad + self.cfg.obs_min_gap
                if dist_to_start < min_req_dist:
                    valid_position = False
                    continue

                for ex, ey, erad in self.obstacles:
                    dist_to_obs = np.hypot(ox - ex, oy - ey)
                    if dist_to_obs < (orad + erad + self.cfg.obs_min_gap):
                        valid_position = False
                        break

                if valid_position:
                    self.obstacles.append((ox, oy, orad))
                    grid_x = int(ox / self.cfg.grid_res)
                    grid_y = int(oy / self.cfg.grid_res)
                    grid_rad = int(orad / self.cfg.grid_res)
                    for gx in range(max(0, grid_x - grid_rad), min(self.cfg.grid_size, grid_x + grid_rad)):
                        for gy in range(max(0, grid_y - grid_rad), min(self.cfg.grid_size, grid_y + grid_rad)):
                            if (gx - grid_x) ** 2 + (gy - grid_y) ** 2 <= grid_rad ** 2:
                                self.global_map[gx, gy] = -1
                    break

        self._update_coverage()
        self.current_guidance_points = [None for _ in range(self.n)]
        self.guidance_age = np.zeros(self.n, dtype=np.int32)
        self._refresh_guidance_points(force=True)
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        rewards = np.zeros(self.n)
        dones = np.zeros(self.n, dtype=bool)
        info = {f'agent_{i}': {} for i in range(self.n)}

        prev_pos = self.agents_pos.copy()
        prev_vel = self.agents_vel.copy()
        prev_covered_grids = np.sum(self.global_map == 1)
        pre_guidance_worlds = [self._get_guidance_world(i) for i in range(self.n)]

        # 1. 运动学更新 (二维)
        for i in range(self.n):
            a_v, a_w = action[i]

            v = ((a_v + 1.0) / 2.0) * self.cfg.v_max
            w = a_w * self.cfg.w_max
            # print(f"[step={self.steps}] agent_{i}: v={v:.3f}, w={w:.3f}")

            self.agents_vel[i, 0] = v
            self.agents_vel[i, 1] = w
            self.agents_theta[i] += w
            self.agents_pos[i, 0] += v * np.cos(self.agents_theta[i])
            self.agents_pos[i, 1] += v * np.sin(self.agents_theta[i])

        # 2. 更新覆盖率并获取 N_new, N_old
        cov_stats = self._update_coverage()

        total_valid_grids = np.sum(self.global_map >= 0)
        covered_grids = np.sum(self.global_map == 1)
        coverage_rate = covered_grids / max(total_valid_grids, 1)
        delta_covered_grids = covered_grids - prev_covered_grids
        coverage_goal_reached = coverage_rate >= self.cfg.coverage_goal
        collision_any = False

        guidance_reached = np.zeros(self.n, dtype=bool)

        # 3. 计算奖励与终止条件
        for i in range(self.n):
            r_components = {}

            # (1) 步数惩罚
            r_step = -self.cfg.c_step
            r_components['step'] = r_step

            # (2) 动作平滑惩罚（惩罚加速度变化即 jerk，而非速度变化）
            # 这样从静止开始运动不会被额外惩罚，只有频繁改变加速方向才会被罚
            accel_now = np.array([self.agents_vel[i, 0] - prev_vel[i, 0],
                                  self.agents_vel[i, 1] - prev_vel[i, 1]])
            accel_prev = np.array([prev_vel[i, 0] - self.prev_vel[i, 0],
                                   prev_vel[i, 1] - self.prev_vel[i, 1]])
            jerk = accel_now - accel_prev
            r_smooth = -self.cfg.c_smooth * float(np.dot(jerk, jerk))
            r_components['smooth'] = r_smooth

            # (3) 协同覆盖奖励（覆盖率越高，新格子奖励越大，激励扫完最后的区域）
            n_new, n_old = cov_stats[i]
            progress_bonus = 1.0 + coverage_rate  # 覆盖率 0.8 时 bonus=1.8x
            r_cov = self.cfg.c_cov * n_new * progress_bonus
            r_overlap = -self.cfg.c_overlap * n_old
            r_components['cov'] = r_cov
            r_components['overlap'] = r_overlap

            # (4) 引导点跟踪奖励：阶段一训练低层多机机动能力
            guidance_world = pre_guidance_worlds[i]
            if guidance_world is not None:
                prev_dist = self._distance(prev_pos[i], guidance_world)
                post_dist = self._distance(self.agents_pos[i], guidance_world)
                r_guidance = self.cfg.c_guidance * (prev_dist - post_dist)
                if post_dist <= self.cfg.guidance_reach_dist:
                    r_guidance += self.cfg.r_guidance_reach
                    guidance_reached[i] = True
            else:
                prev_dist = 0.0
                post_dist = 0.0
                r_guidance = 0.0
            r_components['guidance_dist'] = r_guidance

            # (5) 碰撞与覆盖达标检测
            r_terminal = 0.0
            col_flag = False

            x, y = self.agents_pos[i, 0], self.agents_pos[i, 1]
            if x < 0 or x > self.cfg.env_size or y < 0 or y > self.cfg.env_size:
                col_flag = True

            for ox, oy, orad in self.obstacles:
                if np.hypot(x - ox, y - oy) < (self.cfg.uav_radius + orad):
                    col_flag = True
                    break

            for j in range(self.n):
                if i == j:
                    continue
                if np.hypot(x - self.agents_pos[j, 0], y - self.agents_pos[j, 1]) < (2.0 * self.cfg.uav_radius):
                    col_flag = True
                    break

            if col_flag:
                r_terminal = self.cfg.r_col
                dones[i] = True
                collision_any = True
            elif coverage_goal_reached:
                # 覆盖达标后提前结束，提高训练效率
                r_terminal = self.cfg.r_cov_goal
                dones[i] = True

            r_components['terminal'] = r_terminal

            # 单步总奖励加总与截断
            total_r = sum(r_components.values())
            rewards[i] = np.clip(total_r, -2.0, 2.0)

            info[f'agent_{i}'] = r_components
            info[f'agent_{i}']['clipped_total'] = rewards[i]
            info[f'agent_{i}']['coverage_rate'] = coverage_rate
            info[f'agent_{i}']['delta_covered_grids'] = delta_covered_grids
            info[f'agent_{i}']['covered_grids'] = covered_grids
            info[f'agent_{i}']['total_valid_grids'] = total_valid_grids
            info[f'agent_{i}']['guidance_dist_prev'] = prev_dist
            info[f'agent_{i}']['guidance_dist_post'] = post_dist
            info[f'agent_{i}']['guidance_reached'] = bool(guidance_reached[i])

        truncated = self.steps >= self.cfg.max_steps
        done_all = collision_any or coverage_goal_reached

        self.prev_vel = prev_vel.copy()

        if not done_all and not truncated:
            self._refresh_guidance_points(reached=guidance_reached)

        for i in range(self.n):
            info[f'agent_{i}']['guidance_point'] = self.current_guidance_points[i]

        return self._get_obs(), rewards, done_all, truncated, info

    def _update_coverage(self):
        """更新全局栅格地图并返回每架无人机的新/旧覆盖网格数"""
        stats = []
        for i in range(self.n):
            n_new, n_old = 0, 0
            x, y = self.agents_pos[i, 0], self.agents_pos[i, 1]
            gx = int(x / self.cfg.grid_res)
            gy = int(y / self.cfg.grid_res)
            grad = int(self.cfg.det_radius / self.cfg.grid_res)

            for dx in range(-grad, grad + 1):
                for dy in range(-grad, grad + 1):
                    if dx ** 2 + dy ** 2 <= grad ** 2:
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < self.cfg.grid_size and 0 <= ny < self.cfg.grid_size:
                            cell_val = self.global_map[nx, ny]
                            if cell_val == 0:
                                n_new += 1
                                self.global_map[nx, ny] = 1  # 标记为已覆盖
                            elif cell_val == 1:
                                n_old += 1
            stats.append((n_new, n_old))
        return stats

    def _get_obs(self):
        """构造归一化的局部观测状态 (纯二维)"""
        obs = []
        for i in range(self.n):
            # 1. 自身状态归一化
            x, y = self.agents_pos[i, 0], self.agents_pos[i, 1]
            v, w = self.agents_vel[i, 0], self.agents_vel[i, 1]
            theta = self.agents_theta[i]
            s_self = [
                x / self.cfg.env_size, y / self.cfg.env_size,
                theta / np.pi, v / self.cfg.v_max, w / self.cfg.w_max
            ]

            # 2. 极简版局部地图 (以自身为中心截取 local_map_size)
            half_s = self.cfg.local_map_size // 2
            gx, gy = int(x / self.cfg.grid_res), int(y / self.cfg.grid_res)
            local_map = np.zeros((self.cfg.local_map_size, self.cfg.local_map_size))
            for dx in range(-half_s, half_s):
                for dy in range(-half_s, half_s):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < self.cfg.grid_size and 0 <= ny < self.cfg.grid_size:
                        local_map[dx + half_s, dy + half_s] = self.global_map[nx, ny]
                    else:
                        local_map[dx + half_s, dy + half_s] = -1  # 越界视为障碍物
            s_local = local_map.flatten().tolist()

            # 3. 雷达射线
            s_lidar = np.ones(self.cfg.num_lidar_rays).tolist()

            # 4. 队友共享信息（按距离从近到远排序，消除固定顺序带来的隐式身份）
            teammates = [j for j in range(self.n) if j != i]
            teammates.sort(key=lambda j: np.hypot(self.agents_pos[j, 0] - x, self.agents_pos[j, 1] - y))
            s_shared = []
            for j in teammates:
                dx_r = (self.agents_pos[j, 0] - x) / self.cfg.env_size
                dy_r = (self.agents_pos[j, 1] - y) / self.cfg.env_size
                s_shared.extend([
                    dx_r, dy_r,
                    self.agents_vel[j, 0] / self.cfg.v_max,
                    self.agents_vel[j, 1] / self.cfg.w_max
                ])

            # 5. 引导点特征：距离和相对角度
            s_guidance = self._get_guidance_feature(i)

            # 拼接
            agent_obs = np.concatenate([s_self, s_lidar, s_shared, s_local, s_guidance])
            obs.append(agent_obs)

        return np.array(obs, dtype=np.float32)

    @staticmethod
    def _distance(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    @staticmethod
    def _wrap_to_pi(angle):
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def _get_guidance_world(self, agent_idx):
        if not self.cfg.guidance_enabled:
            return None
        if agent_idx >= len(self.current_guidance_points):
            return None
        point = self.current_guidance_points[agent_idx]
        if point is None:
            return None
        wx, wy = point["world"]
        return np.array([wx, wy], dtype=np.float32)

    def _get_guidance_feature(self, agent_idx):
        guidance_world = self._get_guidance_world(agent_idx)
        if guidance_world is None:
            return [1.0, 0.0]

        x, y = self.agents_pos[agent_idx]
        theta = self.agents_theta[agent_idx]
        dx = float(guidance_world[0] - x)
        dy = float(guidance_world[1] - y)
        dist = float(np.hypot(dx, dy))
        dist_norm = dist / max(self.cfg.env_size, 1e-8)
        target_heading = float(np.arctan2(dy, dx))
        rel_angle = self._wrap_to_pi(target_heading - theta)
        return [dist_norm, rel_angle / np.pi]

    def _guidance_needs_refresh(self, agent_idx, reached):
        if reached is not None and bool(reached[agent_idx]):
            return True
        if self.current_guidance_points[agent_idx] is None:
            return True
        if self.guidance_age[agent_idx] >= self.cfg.guidance_refresh_interval:
            return True

        point = self.current_guidance_points[agent_idx]
        gx, gy = point["grid"]
        if 0 <= gx < self.cfg.grid_size and 0 <= gy < self.cfg.grid_size:
            return self.global_map[gx, gy] != 0
        return True

    def _refresh_guidance_points(self, force=False, reached=None):
        if not self.cfg.guidance_enabled:
            self.current_guidance_points = [None for _ in range(self.n)]
            self.guidance_age.fill(0)
            return

        # 收集需要刷新的 agent 和不需要刷新的 agent 的已有引导点
        needs_refresh = []
        reserved_worlds = []
        for i in range(self.n):
            if force or self._guidance_needs_refresh(i, reached):
                needs_refresh.append(i)
            else:
                self.guidance_age[i] += 1
                point = self.current_guidance_points[i]
                if point is not None:
                    reserved_worlds.append(np.array(point["world"], dtype=np.float32))

        # 随机打乱刷新顺序，避免固定的 agent 0 总是先选
        self.np_random.shuffle(needs_refresh)

        for i in needs_refresh:
            self.current_guidance_points[i] = self._sample_guidance_point(i, reserved_worlds)
            self.guidance_age[i] = 0
            if self.current_guidance_points[i] is not None:
                reserved_worlds.append(np.array(self.current_guidance_points[i]["world"], dtype=np.float32))

    def _sample_guidance_point(self, agent_idx, reserved_worlds):
        candidates = np.argwhere(self.global_map == 0)
        if candidates.size == 0:
            return None

        agent_pos = self.agents_pos[agent_idx]
        worlds = (candidates.astype(np.float32) + 0.5) * float(self.cfg.grid_res)
        dists = np.linalg.norm(worlds - agent_pos, axis=1)

        total_valid = np.sum(self.global_map >= 0)
        covered = np.sum(self.global_map == 1)
        coverage_rate = covered / max(total_valid, 1)

        # 后期（覆盖率>70%）未覆盖格子分散，优先选中等距离目标减少无效行程；
        # 早期优先选远处目标，驱动 agent 快速扩散到全图。
        if coverage_rate > 0.7:
            # 偏好 guidance_reach_dist ~ 20m 范围内的目标
            target_dist = max(self.cfg.guidance_reach_dist * 2, 10.0)
            scores = -np.abs(dists - target_dist)
        else:
            scores = dists.copy()

        # 过近的目标没有机动价值
        near_mask = dists < self.cfg.guidance_reach_dist
        scores[near_mask] -= self.cfg.env_size

        for reserved in reserved_worlds:
            sep = np.linalg.norm(worlds - reserved, axis=1)
            scores[sep < self.cfg.guidance_min_dist] -= self.cfg.env_size

        top_k = int(max(1, min(self.cfg.guidance_candidate_top_k, len(candidates))))
        top_indices = np.argpartition(-scores, top_k - 1)[:top_k]
        choice_idx = int(self.np_random.choice(top_indices))
        gx, gy = candidates[choice_idx]
        wx, wy = worlds[choice_idx]

        return {
            "grid": (int(gx), int(gy)),
            "world": (float(wx), float(wy)),
            "score": float(scores[choice_idx]),
        }

    def get_global_critic_obs(self):
        """
        构造 centralized critic 使用的全局状态:
        - map_obs: [C, H, W], 其中 C=3, H=W=grid_size
            ch0: 已覆盖区域(1/0)
            ch1: 障碍物区域(1/0)
            ch2: 智能体位置热图(单点置 1)
        - vec_obs: 低维全局向量
            [coverage_rate, step_ratio, agents_pos(flatten), agents_vel(flatten)]
        """
        gs = self.cfg.grid_size

        # 基于 global_map 构造二值语义图层
        covered_map = (self.global_map == 1).astype(np.float32)
        obstacle_map = (self.global_map == -1).astype(np.float32)

        # 智能体位置图层
        agent_map = np.zeros((gs, gs), dtype=np.float32)
        for i in range(self.n):
            x, y = self.agents_pos[i, 0], self.agents_pos[i, 1]
            gx = int(x / self.cfg.grid_res)
            gy = int(y / self.cfg.grid_res)
            gx = np.clip(gx, 0, gs - 1)
            gy = np.clip(gy, 0, gs - 1)
            agent_map[gx, gy] = 1.0

        map_obs = np.stack([covered_map, obstacle_map, agent_map], axis=0).astype(np.float32)

        total_valid_grids = np.sum(self.global_map >= 0)
        covered_grids = np.sum(self.global_map == 1)
        coverage_rate = covered_grids / max(total_valid_grids, 1)
        step_ratio = self.steps / max(self.cfg.max_steps, 1)

        pos_norm = (self.agents_pos / self.cfg.env_size).reshape(-1).astype(np.float32)
        vel_norm = self.agents_vel.copy()
        vel_norm[:, 0] = vel_norm[:, 0] / max(self.cfg.v_max, 1e-8)
        vel_norm[:, 1] = vel_norm[:, 1] / max(self.cfg.w_max, 1e-8)
        vel_norm = vel_norm.reshape(-1).astype(np.float32)

        vec_obs = np.concatenate([
            np.array([coverage_rate, step_ratio], dtype=np.float32),
            pos_norm,
            vel_norm
        ]).astype(np.float32)

        return map_obs, vec_obs


class Plot:
    """通用绘图类接口"""

    @staticmethod
    def plot_learning_curve(episode_rewards, title="Multi-UAV Coverage Learning Curve"):
        plt.figure(figsize=(10, 6))

        window_size = 50
        if len(episode_rewards) >= window_size:
            moving_avg = np.convolve(episode_rewards, np.ones(window_size) / window_size, mode='valid')
            plt.plot(np.arange(len(moving_avg)) + window_size - 1, moving_avg, color='red', linewidth=2,
                     label='Moving Average (50 eps)')

        plt.plot(episode_rewards, alpha=0.3, color='blue', label='Episode Reward')
        plt.axhline(y=400, color='g', linestyle='--', label='Max Possible Return')
        plt.axhline(y=-400, color='r', linestyle='--', label='Min Possible Return')

        plt.xlabel('Episodes')
        plt.ylabel('Total Reward')
        plt.title(title)
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        plt.show()
