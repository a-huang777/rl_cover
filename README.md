# UAV Coverage Path Planning based on Reinforcement Learning

基于强化学习的无人机覆盖路径规划项目集，研究单机/多机协同覆盖扫描任务中的分层决策方法。

## 项目总览

```
RL/
├── uav_cover_ppo/        # PPO 覆盖扫描（单机 + 多机分层架构）
├── uav_cover_mappo/      # MAPPO 多机协同覆盖（多智能体分层架构）
├── my_worker/            # PPO 通用训练框架
└── PID/                  # PID 基线控制器
```

## 核心项目

### uav_cover_ppo — 基于 PPO 的分层覆盖扫描

采用分层强化学习架构，支持单机和多机两种场景：

- **单机版 (single_uav_cover)**：单无人机覆盖 50m x 50m 区域，低层 PPO 学习运动控制
- **单机分层版 (single_uav_cover_hl)**：高层 PPO 分配目标区域，低层 PPO 执行微观机动
- **多机分层版 (multi_uav_cover_hl)**：集中式高层为多架无人机分配不同区域，共享低层 Actor 协同覆盖

![单机分层覆盖](uav_cover_ppo/single_uav_cover_hl/simulation/renders/high_level_3d_episode_4.gif)

![多机协同覆盖](uav_cover_ppo/multi_uav_cover_hl/simulation/renders/multi_eg.gif)

### uav_cover_mappo — 基于 MAPPO 的多机协同覆盖

采用 Multi-Agent PPO 算法，多智能体共享策略网络，使用全局 Critic（CNN + MLP）：

- **低层 MAPPO**：3 架无人机共享 Actor，连续动作空间 [v, w]，全局信息熵引导点驱动探索
- **高层 PPO**：集中式决策将地图划分为 5x5 区域，为每个 agent 分配目标，低层执行 option
- **全局引导模块**：信息熵引导 / Frontier 边界推进 / 未覆盖深度引导三种策略

关键特性：
- 参数共享 + Centralized Critic（CNN 处理全局覆盖地图）
- GAE 优势估计 + PPO Clip 更新
- 并行环境采样（8 envs）加速训练
- 3D 仿真可视化，生成飞行轨迹 GIF

---

## 辅助项目

### my_worker — PPO 通用训练框架

基于 PyTorch 的 PPO 算法框架，支持离散/连续动作空间、并行训练、YAML 配置管理。用于快速验证算法思路和自定义环境实验。

### PID �� PID 基线控制器

基于 Stable-Baselines3 的简单 CartPole 训练示例，作为 RL 训练流程的基线参考。

---

## 快速开始

```bash
# 训练低层 PPO（单机覆盖）
cd uav_cover_ppo/single_uav_cover
python train.py

# 训练低层 MAPPO（多机覆盖）
cd uav_cover_mappo/multi_uav_cover
python train.py

# 训练高层 PPO（需要先训练好低层模型）
cd uav_cover_ppo/multi_uav_cover_hl
python train_multi_high_level.py \
    --low-model low_model/actor_step_XXXXX.pth \
    --n-envs 8

# 仿真可视化
cd uav_cover_ppo/multi_uav_cover_hl
python simulation/simulate_high_level_3d.py \
    --high-model high_model/ppo_multi_hl_last.zip \
    --low-model low_model/actor_step_XXXXX.pth
```

## 依赖环境

- Python 3.8+
- PyTorch (CUDA)
- Gymnasium
- Stable-Baselines3
- NumPy / Matplotlib / TensorBoard
