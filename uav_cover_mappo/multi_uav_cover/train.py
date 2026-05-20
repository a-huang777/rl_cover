import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

# conda 环境的 libstdc++ 版本高于系统库，需要优先加载
_conda_lib = os.path.join(sys.prefix, "lib")
_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
if _conda_lib not in _ld_path:
    os.environ["LD_LIBRARY_PATH"] = f"{_conda_lib}:{_ld_path}"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from env import MultiUAVCoverageEnv, Config, Plot


# ==========================================
# 1. 超参数配置 (MAPPO Hyperparameters)
# ==========================================
class PPOConfig:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 并行环境数（充分利用 CPU 核心，提升 GPU 利用率）
    num_envs = 8

    # 训练循环参数
    max_train_steps = 100_000_000  # 总训练环境步数
    rollout_steps = 2048  # 每个 env 每次策略更新前的采样步数
    mini_batch_size = 512  # PPO 更新的 mini-batch 大小
    ppo_epochs = 10  # 每次采样的网络更新轮数

    # 网络与优化器参数
    hidden_dim = 256  # MLP 隐藏层维度 (轻量级，利于边缘端部署)
    lr_actor = 3e-4  # Actor 初始学习率
    lr_critic = 1e-3  # Critic 初始学习率

    # RL 核心参数
    gamma = 0.99  # 折扣因子
    gae_lambda = 0.95  # GAE 平滑参数
    clip_param = 0.2  # PPO 裁剪阈值
    entropy_coef = 0.01  # 熵正则化系数 (鼓励探索)
    vloss_coef = 0.5  # 价值损失系数
    max_grad_norm = 0.5  # 梯度裁剪防爆阈值

    # 日志与保存
    log_interval = 1  # 每隔多少次更新打印一次日志
    save_interval = 50  # 每隔多少次更新保存一次模型


# ==========================================
# 2. 并行环境包装器 (Parallel Env Wrapper)
# ==========================================
class SyncParallelEnv:
    """同步并行环境包装器，管理 num_envs 个独立的 MultiUAVCoverageEnv 实例。

    相比 gymnasium.SyncVectorEnv，额外暴露 get_global_critic_obs() 批量接口，
    以及 reset_env() / get_global_critic_obs_single() 用于 per-env 独立重置。
    """

    def __init__(self, env_fn, num_envs):
        self.envs = [env_fn() for _ in range(num_envs)]
        self.num_envs = num_envs

    def reset(self):
        """重置所有环境，返回 obs [num_envs, num_agents, obs_dim]"""
        results = [env.reset() for env in self.envs]
        obs_list, info_list = zip(*results)
        return np.stack(obs_list, axis=0), list(info_list)

    def step(self, actions):
        """并行 step，actions: [num_envs, num_agents, 2]
        返回 obs [num_envs, num_agents, obs_dim], rewards [num_envs, num_agents],
               dones [num_envs], truncateds [num_envs], infos list[dict]
        """
        results = [env.step(actions[i]) for i, env in enumerate(self.envs)]
        obs, rew, done, trunc, info = zip(*results)
        return (
            np.stack(obs, axis=0),
            np.stack(rew, axis=0),
            np.array(done, dtype=bool),
            np.array(trunc, dtype=bool),
            list(info),
        )

    def get_global_critic_obs(self):
        """返回所有 env 的全局 critic 观测
        map_obs: [num_envs, C, H, W], vec_obs: [num_envs, vec_dim]
        """
        maps, vecs = zip(*[env.get_global_critic_obs() for env in self.envs])
        return np.stack(maps, axis=0), np.stack(vecs, axis=0)

    def reset_env(self, idx):
        """重置单个 env，返回 obs [num_agents, obs_dim]"""
        return self.envs[idx].reset()

    def get_global_critic_obs_single(self, idx):
        """获取单个 env 的全局 critic 观测"""
        return self.envs[idx].get_global_critic_obs()

    def close(self):
        for env in self.envs:
            env.close()


def get_next_version_dir(checkpoint_base_dir):
    os.makedirs(checkpoint_base_dir, exist_ok=True)
    max_version = -1
    for name in os.listdir(checkpoint_base_dir):
        if name.startswith("version_"):
            suffix = name[len("version_"):]
            if suffix.isdigit():
                max_version = max(max_version, int(suffix))
    next_version = max_version + 1
    version_name = f"version_{next_version}"
    version_dir = os.path.join(checkpoint_base_dir, version_name)
    os.makedirs(version_dir, exist_ok=True)
    return version_dir, version_name


# ==========================================
# 2. 网络结构与初始化 (Networks)
# ==========================================
def orthogonal_init(layer, gain=1.0):
    """正交初始化，有效防止深度网络梯度消失/爆炸，PPO 标配"""
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0)


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(1, action_dim))  # 独立可学习的对数标准差

        # 初始化
        self.net.apply(orthogonal_init)
        orthogonal_init(self.mean_layer, gain=0.01)  # 动作输出层 gain 设小，保证初始动作在 0 附近

    def forward(self, obs):
        x = self.net(obs)
        mean = torch.tanh(self.mean_layer(x))  # 将均值限制在 [-1, 1] 之间
        std = self.log_std.exp().expand_as(mean)
        return mean, std


class Critic(nn.Module):
    def __init__(self, map_channels, vec_dim, hidden_dim):
        super(Critic, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(map_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.vec_net = nn.Sequential(
            nn.Linear(vec_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        self.head = nn.Sequential(
            nn.Linear(64 + hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.vec_net.apply(orthogonal_init)
        self.head.apply(orthogonal_init)

    def forward(self, global_map, global_vec):
        map_feat = self.cnn(global_map).flatten(start_dim=1)
        vec_feat = self.vec_net(global_vec)
        fusion = torch.cat([map_feat, vec_feat], dim=-1)
        return self.head(fusion)


# ==========================================
# 3. 经验回放池 (Rollout Buffer)
# ==========================================
class RolloutBuffer:
    def __init__(self, steps, num_envs, num_agents, obs_dim, map_channels, map_size, vec_dim, action_dim, device):
        # 所有 tensor shape: [steps, num_envs, num_agents, ...]
        self.obs        = torch.zeros((steps, num_envs, num_agents, obs_dim),                          dtype=torch.float32).to(device)
        self.global_map = torch.zeros((steps, num_envs, num_agents, map_channels, map_size, map_size), dtype=torch.float32).to(device)
        self.global_vec = torch.zeros((steps, num_envs, num_agents, vec_dim),                          dtype=torch.float32).to(device)
        self.actions    = torch.zeros((steps, num_envs, num_agents, action_dim),                       dtype=torch.float32).to(device)
        self.logprobs   = torch.zeros((steps, num_envs, num_agents, 1),                                dtype=torch.float32).to(device)
        self.rewards    = torch.zeros((steps, num_envs, num_agents, 1),                                dtype=torch.float32).to(device)
        self.values     = torch.zeros((steps, num_envs, num_agents, 1),                                dtype=torch.float32).to(device)
        self.dones      = torch.zeros((steps, num_envs, num_agents, 1),                                dtype=torch.float32).to(device)
        self.step = 0
        self.max_steps = steps

    def add(self, obs, global_map, global_vec, action, logprob, reward, value, done):
        # 每个输入 shape: [num_envs, num_agents, ...]
        self.obs[self.step]        = obs
        self.global_map[self.step] = global_map
        self.global_vec[self.step] = global_vec
        self.actions[self.step]    = action
        self.logprobs[self.step]   = logprob
        self.rewards[self.step]    = reward
        self.values[self.step]     = value
        self.dones[self.step]      = done
        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns_and_advantages(self, next_value, next_done, gamma, gae_lambda):
        """计算 GAE 优势函数
        next_value: [num_envs, num_agents, 1]
        next_done:  [num_envs, num_agents, 1]
        """
        advantages = torch.zeros_like(self.rewards)
        # 必须是 tensor 而非标量，确保各 env 的 GAE 累积独立不混
        last_gae_lam = torch.zeros_like(next_value)
        for t in reversed(range(self.max_steps)):
            if t == self.max_steps - 1:
                next_non_terminal = 1.0 - next_done
                next_values = next_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_values = self.values[t + 1]

            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            advantages[t] = last_gae_lam

        returns = advantages + self.values
        return returns, advantages


# ==========================================
# 4. MAPPO 算法主体 (Agent)
# ==========================================
class MAPPO:
    def __init__(self, obs_dim, action_dim, num_agents, map_channels, map_size, vec_dim, config):
        self.cfg = config
        self.num_agents = num_agents

        self.actor = Actor(obs_dim, action_dim, self.cfg.hidden_dim).to(self.cfg.device)
        self.critic = Critic(map_channels, vec_dim, self.cfg.hidden_dim).to(self.cfg.device)

        self.optimizer_actor = optim.Adam(self.actor.parameters(), lr=self.cfg.lr_actor, eps=1e-5)
        self.optimizer_critic = optim.Adam(self.critic.parameters(), lr=self.cfg.lr_critic, eps=1e-5)

        self.buffer = RolloutBuffer(
            self.cfg.rollout_steps, self.cfg.num_envs, num_agents, obs_dim,
            map_channels, map_size, vec_dim, action_dim, self.cfg.device
        )

    def get_action_and_value(self, obs, global_map, global_vec, deterministic=False):
        with torch.no_grad():
            mean, std = self.actor(obs)
            dist = Normal(mean, std)
            if deterministic:
                action = mean
            else:
                action = dist.sample()

            # 限制动作边界
            action = torch.clamp(action, -1.0, 1.0)
            logprob = dist.log_prob(action).sum(dim=-1, keepdim=True)
            value = self.critic(global_map, global_vec)
        return action, logprob, value

    def evaluate_actions(self, obs, global_map, global_vec, actions):
        mean, std = self.actor(obs)
        dist = Normal(mean, std)
        logprobs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        values = self.critic(global_map, global_vec)
        return logprobs, values, entropy

    def update(self):
        # 1. 获取并处理数据
        obs = self.buffer.obs.view(-1, self.buffer.obs.shape[-1])
        global_map = self.buffer.global_map.view(
            -1,
            self.buffer.global_map.shape[-3],
            self.buffer.global_map.shape[-2],
            self.buffer.global_map.shape[-1]
        )
        global_vec = self.buffer.global_vec.view(-1, self.buffer.global_vec.shape[-1])
        actions = self.buffer.actions.view(-1, self.buffer.actions.shape[-1])
        old_logprobs = self.buffer.logprobs.view(-1, 1)

        # 优势归一化 (Mini-batch 级别外的一层归一化)
        returns = self.buffer.returns.view(-1, 1)
        advantages = self.buffer.advantages.view(-1, 1)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_size = obs.shape[0]
        indices = np.arange(dataset_size)

        total_loss, actor_loss, critic_loss = 0, 0, 0

        # 2. PPO 多轮迭代更新
        for _ in range(self.cfg.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, self.cfg.mini_batch_size):
                end = start + self.cfg.mini_batch_size
                mb_inds = indices[start:end]

                mb_obs = obs[mb_inds]
                mb_global_map = global_map[mb_inds]
                mb_global_vec = global_vec[mb_inds]
                mb_actions = actions[mb_inds]
                mb_advantages = advantages[mb_inds]
                mb_returns = returns[mb_inds]
                mb_old_logprobs = old_logprobs[mb_inds]

                # 前向传播计算新的概率和价值
                new_logprobs, values, entropy = self.evaluate_actions(mb_obs, mb_global_map, mb_global_vec, mb_actions)

                # 策略损失 (Actor)
                ratio = torch.exp(new_logprobs - mb_old_logprobs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * mb_advantages
                loss_pi = -torch.min(surr1, surr2).mean()

                # 价值损失 (Critic)
                loss_v = nn.MSELoss()(values, mb_returns)

                # 熵正则化 (鼓励探索)
                loss_ent = entropy.mean()

                # 总损失
                loss = loss_pi + self.cfg.vloss_coef * loss_v - self.cfg.entropy_coef * loss_ent

                # 梯度反向传播
                self.optimizer_actor.zero_grad()
                self.optimizer_critic.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
                self.optimizer_actor.step()
                self.optimizer_critic.step()

                total_loss += loss.item()
                actor_loss += loss_pi.item()
                critic_loss += loss_v.item()

        num_updates = self.cfg.ppo_epochs * (dataset_size // self.cfg.mini_batch_size)
        return total_loss / num_updates, actor_loss / num_updates, critic_loss / num_updates

    def lr_decay(self, current_step, total_steps):
        """学习率线性衰减"""
        # lr_a = self.cfg.lr_actor * (1 - current_step / total_steps)
        # lr_c = self.cfg.lr_critic * (1 - current_step / total_steps)
        lr_a = self.cfg.lr_actor 
        lr_c = self.cfg.lr_critic 
        for param_group in self.optimizer_actor.param_groups:
            param_group['lr'] = lr_a
        for param_group in self.optimizer_critic.param_groups:
            param_group['lr'] = lr_c


# ==========================================
# 5. 训练主循环 (Main Runner)
# ==========================================
def train():
    cfg = PPOConfig()
    num_envs = cfg.num_envs

    # 用单个 env 实例获取维度信息，然后构建并行包装器
    _ref_env = MultiUAVCoverageEnv(Config())
    obs_dim    = _ref_env.observation_space.shape[1]
    action_dim = _ref_env.action_space.shape[1]
    num_agents = _ref_env.n
    _map, _vec = _ref_env.get_global_critic_obs()
    map_channels, map_size, vec_dim = _map.shape[0], _map.shape[1], _vec.shape[0]
    _ref_env.close()

    envs = SyncParallelEnv(lambda: MultiUAVCoverageEnv(Config()), num_envs)

    train_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_base_dir = os.path.join(train_dir, "check_point")
    checkpoint_root, version_name = get_next_version_dir(checkpoint_base_dir)
    model_dir = os.path.join(checkpoint_root, "model")
    tensorboard_dir = os.path.join(checkpoint_root, "tensorboard")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_dir)
    print(f"Checkpoint version: {version_name}  |  num_envs={num_envs}")

    agent = MAPPO(obs_dim, action_dim, num_agents, map_channels, map_size, vec_dim, cfg)

    # ── 初始化所有 env 的状态 ──────────────────────────────────────────────────
    def _make_tensors(obs_np, map_np, vec_np):
        """将 numpy 观测转为训练用 tensor，并将全局 critic obs 扩展到 num_agents 维"""
        obs_t = torch.tensor(obs_np, dtype=torch.float32).to(cfg.device)
        # map_np: [num_envs, C, H, W] → [num_envs, num_agents, C, H, W]
        map_t = torch.tensor(map_np, dtype=torch.float32).to(cfg.device)
        map_t = map_t.unsqueeze(1).expand(num_envs, num_agents, map_channels, map_size, map_size).contiguous()
        # vec_np: [num_envs, vec_dim] → [num_envs, num_agents, vec_dim]
        vec_t = torch.tensor(vec_np, dtype=torch.float32).to(cfg.device)
        vec_t = vec_t.unsqueeze(1).expand(num_envs, num_agents, vec_dim).contiguous()
        return obs_t, map_t, vec_t

    obs_np, _ = envs.reset()
    map_np, vec_np = envs.get_global_critic_obs()
    obs_tensor, global_map_tensor, global_vec_tensor = _make_tensors(obs_np, map_np, vec_np)

    global_step = 0
    num_updates = int(cfg.max_train_steps // (cfg.rollout_steps * num_envs))

    all_ep_rewards = []

    # per-env 回合统计
    ep_reward_per_env   = np.zeros(num_envs)
    ep_len_per_env      = np.zeros(num_envs, dtype=int)
    ep_cov_grids_per_env = np.zeros(num_envs)

    window_size = 50
    history_rewards, history_lens, history_cov, history_cov_rate = [], [], [], []

    print("\n" + "=" * 80)
    print("   Step |  Avg_Rew | Avg_Len | Avg_Loss | Avg_CovRate | Avg_Cov_Grids |   FPS")
    print("=" * 80)

    start_time = time.time()
    # 记录最后一步的 done/truncated，供 GAE bootstrap 使用
    dones     = np.zeros(num_envs, dtype=bool)
    truncateds = np.zeros(num_envs, dtype=bool)

    for update in range(1, num_updates + 1):
        # --- 阶段 1：环境交互与数据收集 ---
        for step in range(cfg.rollout_steps):
            global_step += num_envs

            # 动作采样：flatten [num_envs, num_agents, obs_dim] → [num_envs*num_agents, obs_dim]
            obs_flat     = obs_tensor.view(-1, obs_dim)
            map_flat     = global_map_tensor.view(-1, map_channels, map_size, map_size)
            vec_flat     = global_vec_tensor.view(-1, vec_dim)
            action_flat, logprob_flat, value_flat = agent.get_action_and_value(obs_flat, map_flat, vec_flat)

            # reshape 回 [num_envs, num_agents, ...]
            action  = action_flat.view(num_envs, num_agents, action_dim)
            logprob = logprob_flat.view(num_envs, num_agents, 1)
            value   = value_flat.view(num_envs, num_agents, 1)

            action_np = action.cpu().numpy()  # [num_envs, num_agents, 2]

            # 并行 step
            next_obs_np, rewards_np, dones, truncateds, infos = envs.step(action_np)
            # rewards_np: [num_envs, num_agents]
            # dones/truncateds: [num_envs]

            # 累积 per-env 统计
            ep_reward_per_env   += rewards_np.sum(axis=1) / num_agents
            ep_len_per_env      += 1
            for e in range(num_envs):
                for i in range(num_agents):
                    ep_cov_grids_per_env[e] += infos[e][f'agent_{i}']['cov'] / envs.envs[0].cfg.c_cov

            # 构造 buffer 所需 tensor
            next_obs_np_copy = next_obs_np.copy()
            next_map_np, next_vec_np = envs.get_global_critic_obs()

            reward_tensor = torch.tensor(rewards_np, dtype=torch.float32).unsqueeze(-1).to(cfg.device)
            # done 广播：[num_envs] → [num_envs, num_agents, 1]
            done_flags = (dones | truncateds).astype(np.float32)
            done_tensor = torch.tensor(done_flags, dtype=torch.float32).to(cfg.device)
            done_tensor = done_tensor.view(num_envs, 1, 1).expand(num_envs, num_agents, 1).contiguous()

            agent.buffer.add(obs_tensor, global_map_tensor, global_vec_tensor,
                             action, logprob, reward_tensor, value, done_tensor)

            # per-env 独立重置：只重置已结束的 env
            for e in range(num_envs):
                if dones[e] or truncateds[e]:
                    # 记录本回合统计
                    all_ep_rewards.append(ep_reward_per_env[e])
                    history_rewards.append(ep_reward_per_env[e])
                    history_lens.append(ep_len_per_env[e])
                    history_cov.append(ep_cov_grids_per_env[e])
                    history_cov_rate.append(infos[e]['agent_0']['coverage_rate'] * 100.0)
                    if len(history_rewards) > window_size:
                        history_rewards.pop(0); history_lens.pop(0)
                        history_cov_rate.pop(0); history_cov.pop(0)

                    # 重置该 env，更新对应位置的观测
                    single_obs, _ = envs.reset_env(e)
                    single_map, single_vec = envs.get_global_critic_obs_single(e)
                    next_obs_np_copy[e] = single_obs
                    next_map_np[e] = single_map
                    next_vec_np[e] = single_vec

                    ep_reward_per_env[e]    = 0.0
                    ep_len_per_env[e]       = 0
                    ep_cov_grids_per_env[e] = 0.0

            obs_tensor, global_map_tensor, global_vec_tensor = _make_tensors(
                next_obs_np_copy, next_map_np, next_vec_np
            )

        # --- 阶段 2：计算优势与网络更新 ---
        with torch.no_grad():
            map_flat  = global_map_tensor.view(-1, map_channels, map_size, map_size)
            vec_flat  = global_vec_tensor.view(-1, vec_dim)
            nv_flat   = agent.critic(map_flat, vec_flat)
            next_value = nv_flat.view(num_envs, num_agents, 1)

            done_flags = (dones | truncateds).astype(np.float32)
            next_done  = torch.tensor(done_flags, dtype=torch.float32).to(cfg.device)
            next_done  = next_done.view(num_envs, 1, 1).expand(num_envs, num_agents, 1).contiguous()

        returns, advantages = agent.buffer.compute_returns_and_advantages(
            next_value, next_done, cfg.gamma, cfg.gae_lambda
        )
        agent.buffer.returns    = returns
        agent.buffer.advantages = advantages

        avg_loss, a_loss, c_loss = agent.update()
        agent.buffer.clear()

        agent.lr_decay(global_step, cfg.max_train_steps)
        lr_actor  = agent.optimizer_actor.param_groups[0]["lr"]
        lr_critic = agent.optimizer_critic.param_groups[0]["lr"]

        writer.add_scalar("train/loss_total",  avg_loss, global_step)
        writer.add_scalar("train/loss_actor",  a_loss,   global_step)
        writer.add_scalar("train/loss_critic", c_loss,   global_step)
        writer.add_scalar("train/lr_actor",    lr_actor,  global_step)
        writer.add_scalar("train/lr_critic",   lr_critic, global_step)
        if len(history_rewards) > 0:
            writer.add_scalar("train/avg_reward_window",       np.mean(history_rewards),  global_step)
            writer.add_scalar("train/avg_episode_len_window",  np.mean(history_lens),     global_step)
            writer.add_scalar("train/avg_coverage_rate_window",np.mean(history_cov_rate), global_step)
            writer.add_scalar("train/avg_coverage_grids_window",np.mean(history_cov),     global_step)

        # --- 阶段 3：日志输出与模型保存 ---
        if update % cfg.log_interval == 0 and len(history_rewards) > 0:
            fps = int(global_step / (time.time() - start_time))
            avg_rew      = np.mean(history_rewards)
            avg_l        = np.mean(history_lens)
            avg_cov_rate = np.mean(history_cov_rate)
            avg_c        = np.mean(history_cov)
            print(
                f"{global_step:>7} | {avg_rew:>8.2f} | {avg_l:>7.0f} | {avg_loss:>8.4f} | "
                f"{avg_cov_rate:>9.1f}% | {avg_c:>13.1f} | {fps:>5}"
            )

        if update % cfg.save_interval == 0:
            torch.save(agent.actor.state_dict(),  os.path.join(model_dir, f"actor_step_{global_step}.pth"))
            torch.save(agent.critic.state_dict(), os.path.join(model_dir, f"critic_step_{global_step}.pth"))

    print("=" * 80)
    print("Training Completed! Generating final learning curves...")
    envs.close()
    Plot.plot_learning_curve(all_ep_rewards, title="MAPPO Multi-UAV Cooperative Coverage")
    writer.close()


if __name__ == "__main__":
    train()
