"""
多智能体集中式高层 PPO 训练脚本

用法：
    python train_high_level.py --low-model low_model/actor_step_24576000.pth

并行训练（多进程）：
    python train_high_level.py \
        --low-model low_model/actor_step_24576000.pth \
        --n-envs 8 --use-subproc \
        --total-timesteps 2000000
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
os.environ.setdefault("OMP_NUM_THREADS", "1")
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_THIS_DIR, "simulation", ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

_conda_lib = os.path.join(sys.prefix, "lib")
_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
if _conda_lib not in _ld_path:
    os.environ["LD_LIBRARY_PATH"] = f"{_conda_lib}:{_ld_path}"
    os.execv(sys.executable, [sys.executable] + sys.argv)

if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from multi_high_level_env import MultiAgentHighLevelEnv, MultiHighLevelConfig
from env import Config


def get_next_version_dir(base_dir: str):
    os.makedirs(base_dir, exist_ok=True)
    max_v = -1
    for name in os.listdir(base_dir):
        if name.startswith("version_") and name[8:].isdigit():
            max_v = max(max_v, int(name[8:]))
    version_name = f"version_{max_v + 1}"
    version_dir = os.path.join(base_dir, version_name)
    os.makedirs(version_dir, exist_ok=True)
    return version_dir, version_name


def parse_args():
    p = argparse.ArgumentParser(description="Train high-level PPO for multi-UAV coverage")
    p.add_argument("--low-model", required=True,
                   help="Path to MAPPO low-level actor .pth checkpoint")
    p.add_argument("--num-agents", type=int, default=3)
    p.add_argument("--n-envs", type=int, default=8,
                   help="Number of parallel environments")
    p.add_argument("--total-timesteps", type=int, default=20_000_000)
    p.add_argument("--grid-bins", type=int, default=5,
                   help="Grid partition: grid_bins x grid_bins regions")
    p.add_argument("--option-horizon", type=int, default=15,
                   help="Low-level steps per high-level decision")
    p.add_argument("--max-high-steps", type=int, default=80,
                   help="Max high-level decisions per episode")
    p.add_argument("--use-subproc", action="store_true", default=False,
                   help="Use SubprocVecEnv for true multi-process parallelism")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=512,
                   help="Rollout steps per env before each update")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--checkpoint-dir", default="check_point_hl")
    p.add_argument("--resume", default=None,
                   help="Path to a saved model .zip to resume training from")
    return p.parse_args()


def train():
    args = parse_args()

    low_model_path = args.low_model
    if not os.path.isabs(low_model_path):
        low_model_path = os.path.join(_THIS_DIR, low_model_path)
    if not os.path.exists(low_model_path):
        raise FileNotFoundError(f"low-level model not found: {low_model_path}")

    hl_cfg = MultiHighLevelConfig(
        grid_bins=args.grid_bins,
        option_horizon=args.option_horizon,
        max_high_steps=args.max_high_steps,
    )

    checkpoint_base = os.path.join(_THIS_DIR, args.checkpoint_dir)
    version_dir, version_name = get_next_version_dir(checkpoint_base)
    model_dir = os.path.join(version_dir, "model")
    tb_dir = os.path.join(version_dir, "tensorboard")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)

    print("=" * 60)
    print(f"  High-Level PPO Training")
    print("=" * 60)
    print(f"  version       : {version_name}")
    print(f"  num_agents    : {args.num_agents}")
    print(f"  grid_bins     : {hl_cfg.grid_bins}x{hl_cfg.grid_bins} = {hl_cfg.grid_bins**2} regions")
    print(f"  option_horizon: {hl_cfg.option_horizon}")
    print(f"  max_high_steps: {hl_cfg.max_high_steps}")
    print(f"  n_envs        : {args.n_envs}")
    print(f"  total_steps   : {args.total_timesteps:,}")
    print(f"  n_steps       : {args.n_steps}")
    print(f"  batch_size    : {args.batch_size}")
    print(f"  lr            : {args.lr}")
    print(f"  ent_coef      : {args.ent_coef}")
    print(f"  low model     : {low_model_path}")
    print(f"  model_dir     : {model_dir}")
    print(f"  tensorboard   : {tb_dir}")
    if args.resume:
        print(f"  resume from   : {args.resume}")
    print("=" * 60)

    def make_env(rank: int):
        def _init():
            env_cfg = Config()
            return MultiAgentHighLevelEnv(
                low_level_model_path=low_model_path,
                env_cfg=env_cfg,
                hl_cfg=hl_cfg,
                num_agents=args.num_agents,
                deterministic_low_level=True,
            )
        return _init

    env_fns = [make_env(i) for i in range(args.n_envs)]
    if args.use_subproc and args.n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)

    if args.resume and os.path.exists(args.resume):
        model = PPO.load(args.resume, env=vec_env, device="auto")
        model.learning_rate = args.lr
        print(f"Resumed from {args.resume}")
    else:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            device="auto",
            tensorboard_log=tb_dir,
            verbose=1,
        )

    save_freq = max(args.total_timesteps // 2000, 50_000)
    checkpoint_cb = CheckpointCallback(
        save_freq=save_freq // args.n_envs,
        save_path=model_dir,
        name_prefix="ppo_hl",
    )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=checkpoint_cb,
        progress_bar=True,
    )

    final_path = os.path.join(model_dir, "ppo_hl_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model saved: {final_path}")

    last_path = os.path.join(_THIS_DIR, "high_model", "ppo_multi_hl_last.zip")
    os.makedirs(os.path.dirname(last_path), exist_ok=True)
    model.save(last_path)
    print(f"Also saved to: {last_path}")

    vec_env.close()


if __name__ == "__main__":
    train()
