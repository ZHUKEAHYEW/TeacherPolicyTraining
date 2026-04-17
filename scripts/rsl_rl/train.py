# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL using local motion datasets."""

import argparse
import os
import pathlib
import pickle
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# ------------------------
# 自定义 dump_pickle
# ------------------------
def dump_pickle(file_path, obj):
    with open(file_path, "wb") as f:
        pickle.dump(obj, f)


# ------------------------
# argparse
# ------------------------
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL using local motion datasets.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of recorded video in steps.")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument("--task", type=str, default=None, help="Task name.")
parser.add_argument("--seed", type=int, default=None, help="Random seed.")
parser.add_argument("--max_iterations", type=int, default=None, help="Max RL training iterations.")

# 多轨迹训练
parser.add_argument(
    "--motion_dir",
    type=str,
    required=True,
    help="Directory containing local .npz motion files.",
)
parser.add_argument(
    "--manifest_file",
    type=str,
    required=True,
    help="Path to batch_manifest.json.",
)

# RSL-RL args
cli_args.add_rsl_rl_args(parser)
# AppLauncher args
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

# clear argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ------------------------
# core imports
# ------------------------
import gymnasium as gym
import torch

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io.yaml import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlOnPolicyRunnerCfg,
):
    """Train with RSL-RL agent."""

    # ------------------------
    # CLI overrides
    # ------------------------
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    # seed & device
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    # ------------------------
    # motion dataset config
    # ------------------------
    motion_dir = pathlib.Path(args_cli.motion_dir).resolve()
    manifest_path = pathlib.Path(args_cli.manifest_file).resolve()

    if not motion_dir.exists():
        print(f"[ERROR] Motion directory not found at: {motion_dir}")
        simulation_app.close()
        sys.exit(1)

    if not manifest_path.exists():
        print(f"[ERROR] Manifest file not found at: {manifest_path}")
        simulation_app.close()
        sys.exit(1)

    motion_files = sorted(motion_dir.glob("*.npz"))
    if len(motion_files) == 0:
        print(f"[ERROR] No .npz files found in: {motion_dir}")
        simulation_app.close()
        sys.exit(1)

    # 新版多轨迹接口
    env_cfg.commands.motion.motion_dir = str(motion_dir)
    env_cfg.commands.motion.manifest_file = str(manifest_path)
    env_cfg.commands.motion.motion_file = None  # 明确关闭旧单文件模式

    print(f"[INFO] Using motion directory : {env_cfg.commands.motion.motion_dir}")
    print(f"[INFO] Using manifest file    : {env_cfg.commands.motion.manifest_file}")
    print(f"[INFO] Found {len(motion_files)} motion files.")

    # ------------------------
    # log dirs
    # ------------------------
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # ------------------------
    # create env
    # ------------------------
    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    # video wrapper
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert multi-agent to single-agent if needed
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # ------------------------
    # runner
    # ------------------------
    runner = OnPolicyRunner(
        env,
        agent_cfg.to_dict(),
        log_dir=log_dir,
        device=agent_cfg.device,
    )

    runner.add_git_repo_to_log(__file__)

    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)

    # ------------------------
    # save cfg
    # ------------------------
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # ------------------------
    # train
    # ------------------------
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=True,
    )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()