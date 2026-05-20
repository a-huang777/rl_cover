# UAV Coverage MAPPO

基于 `MAPPO + PPO` 的多无人机协同覆盖扫描实验仓库。

当前仓库包含两套核心实验：

- `multi_uav_cover`：低层多智能体连续控制，使用自实现 `MAPPO`
- `multi_uav_cover_hl`：高层集中式区域分配，使用 `Stable-Baselines3 PPO`，下层执行器为共享 `MAPPO Actor`

环境本体是二维覆盖任务；`simulation/` 下的脚本会将轨迹抬升到固定高度并导出 3D GIF。

| 低层 MAPPO | 分层 MAPPO + PPO |
|---|---|
| ![low-level](multi_uav_cover/simulation/renders/multi_uav_3d_episode_1.gif) | ![hierarchical](multi_uav_cover_hl/simulation/renders/multi_uav_3d_episode_1.gif) |

## 目录结构

```text
.
├── multi_uav_cover/
│   ├── env.py
│   ├── global_guidance.py
│   ├── train.py
│   ├── model_test.py
│   ├── env_test.py
│   ├── model/                        # 仓库内置低层 Actor 权重示例
│   └── simulation/
└── multi_uav_cover_hl/
    ├── env.py
    ├── multi_high_level_env.py
    ├── train_high_level.py
    ├── env_test.py
    ├── low_model/                    # 分层模式下使用的低层 Actor 权重
    ├── high_model/                   # 分层模式下使用的高层 PPO 权重
    └── simulation/
```

## 方法概览

### 低层：MAPPO 连续控制

`multi_uav_cover/train.py` 实现了一套自定义 `MAPPO` 训练流程：

- 多个 agent 共享一套 `Actor`
- `Critic` 使用全局地图 CNN + 全局向量特征 MLP
- 动作空间为连续 `[v, w]`
- 支持同步并行环境采样 `SyncParallelEnv`
- 训练日志写入 TensorBoard，权重按步数保存为 `.pth`

低层环境定义在 `multi_uav_cover/env.py`，默认特征包括：

- 地图大小：`50m x 50m`
- 栅格分辨率：`2m`
- agent 数量：默认 `3`
- 观测：自身状态 + 激光雷达 + 队友特征 + 局部地图 + 引导点特征
- 奖励：新覆盖、重叠惩罚、引导点跟踪、动作平滑、终止奖励

### 高层：集中式 PPO 区域分配

`multi_uav_cover_hl/multi_high_level_env.py` 将地图划分为 `grid_bins x grid_bins` 区域，高层策略一次为每个 agent 分配一个目标区域：

1. 高层 PPO 输出 `MultiDiscrete([num_regions] * num_agents)` 动作
2. 每个区域中心转成世界坐标引导点
3. 共享低层 `MAPPO Actor` 执行 `option_horizon` 步微观控制
4. 高层按团队覆盖增量、重复分配、扫描重叠、机间距离等得到 team reward

高层默认奖励里包含这些关键项：

- `w_cov`：全局覆盖率增量奖励
- `w_new`：新覆盖栅格增量奖励
- `w_duplicate`：多个 agent 选同一区域惩罚
- `w_scan_overlap`：局部扫描重叠惩罚
- `w_agent_collision`：机间碰撞惩罚
- `reach_bonus`：到达引导点奖励

## 依赖

建议使用 `Python 3.10+`。最少需要：

```bash
pip install numpy gymnasium matplotlib pillow torch tensorboard
```

高层 PPO 和分层可视化还需要：

```bash
pip install stable-baselines3 tqdm rich
```

仓库中的训练/仿真脚本还内置了这些运行兼容处理：

- `MPLCONFIGDIR` 定向到仓库内目录
- 优先加载当前 conda 环境的 `libstdc++`
- 高层训练脚本设置了 `MKL_THREADING_LAYER=GNU` 和 `OMP_NUM_THREADS=1`

## 快速开始

### 1. 训练低层 MAPPO

```bash
cd multi_uav_cover
python train.py
```

默认训练配置来自 `multi_uav_cover/train.py`：

- `num_envs = 8`
- `max_train_steps = 100_000_000`
- `rollout_steps = 2048`
- `mini_batch_size = 512`
- `ppo_epochs = 10`

输出位置：

- checkpoint：`multi_uav_cover/check_point/version_N/model/`
- TensorBoard：`multi_uav_cover/check_point/version_N/tensorboard/`

保存文件名示例：

- `actor_step_24576000.pth`
- `critic_step_24576000.pth`

### 2. 训练高层 PPO

```bash
cd multi_uav_cover_hl
python train_high_level.py \
  --low-model low_model/actor_step_24576000.pth \
  --n-envs 8 \
  --total-timesteps 20000000
```

常用参数：

- `--low-model`：低层 `MAPPO Actor` 权重，必填
- `--num-agents`：agent 数量，默认 `3`
- `--grid-bins`：区域划分粒度，默认 `5`
- `--option-horizon`：每次高层决策后低层执行步数，默认 `15`
- `--max-high-steps`：单回合高层最大决策步数，默认 `80`
- `--n-envs`：并行环境数，默认 `8`
- `--use-subproc`：启用 `SubprocVecEnv`
- `--resume`：从已有 `.zip` 模型继续训练

输出位置：

- checkpoint：`multi_uav_cover_hl/check_point_hl/version_N/model/`
- TensorBoard：`multi_uav_cover_hl/check_point_hl/version_N/tensorboard/`

训练完成后脚本还会额外保存一个最近权重到：

- `multi_uav_cover_hl/high_model/ppo_multi_hl_last.zip`

注意：仓库当前已提交的示例文件名是 `multi_uav_cover_hl/high_model/ppo_hl_last.zip`，和训练脚本输出名不一致。运行可视化时建议显式传入模型路径，不要依赖猜测的默认名。

## 可视化

### 低层 MAPPO 可视化

如果传 `--model`，脚本会加载训练好的 Actor；如果不传，则使用随机策略做对照。

```bash
cd multi_uav_cover
python simulation/simulate_high_level_3d.py \
  --model model/actor_step_24576000.pth \
  --episodes 1
```

随机策略对照：

```bash
cd multi_uav_cover
python simulation/simulate_high_level_3d.py --episodes 1
```

### 分层模式可视化

分层模式需要同时提供高层和低层模型：

```bash
cd multi_uav_cover_hl
python simulation/simulate_high_level_3d.py \
  --high-model high_model/ppo_hl_last.zip \
  --low-model low_model/actor_step_24576000.pth \
  --episodes 1
```

这个脚本还有两种模式：

- 只传 `--model`：按单层低层 Actor 直接跑环境
- 同时传 `--high-model` 和 `--low-model`：按分层模式运行

常用可视化参数：

- `--episodes`：渲染回合数
- `--fps`：GIF 帧率
- `--frame-stride`：抽帧间隔
- `--altitude`：渲染高度
- `--view-elev` / `--view-azim`：3D 相机角度
- `--show`：保存后弹出 Matplotlib 窗口

输出目录默认都是：

- `simulation/renders/`

## 测试脚本

仓库里还有两类辅助脚本：

- `env_test.py`：环境级检查
- `model_test.py`：旧版低层模型可视化测试脚本

其中 `multi_uav_cover/model_test.py` 里模型路径是写死的，更适合临时调试，不如 `simulation/simulate_high_level_3d.py` 通用。

## TensorBoard

低层 MAPPO：

```bash
tensorboard --logdir multi_uav_cover/check_point
```

高层 PPO：

```bash
tensorboard --logdir multi_uav_cover_hl/check_point_hl
```

## 运行约定

- 这两个模块大量使用 `from env import ...` 这类本地导入，务必进入对应子目录后再执行脚本。
- `multi_uav_cover_hl` 里的低层 Actor 观测维度默认按 `3` 个 agent 设计；切换 `--num-agents` 前，最好确认低层模型是否与之匹配。
- 高层仿真脚本对旧 NumPy checkpoint 做了兼容处理，但如果你自己换了环境，仍建议显式锁定 `numpy`、`torch`、`stable-baselines3` 版本。

## 仓库现状建议

如果你接下来准备继续维护这个仓库，优先值得整理的是：

1. 补一份明确的 `requirements.txt` 或 `environment.yml`
2. 统一高层最近权重命名，消除 `ppo_hl_last.zip` / `ppo_multi_hl_last.zip` 分裂
3. 给低层 `train.py` 增加 CLI 参数，避免必须手改源码超参数
4. 把 `model_test.py` 这种硬编码路径脚本收敛到统一可视化入口
