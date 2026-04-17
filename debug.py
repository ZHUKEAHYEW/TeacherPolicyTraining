import argparse
import pathlib
import sys
import time

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# -------------------------
# argparse
# -------------------------
parser = argparse.ArgumentParser(description="Visualize robot root and terrain root positions.")
parser.add_argument("--task", type=str, required=True, help="Task name, e.g. Tracking-Flat-G1-v0")
parser.add_argument("--motion_file", type=str, required=True, help="Path to the local .npz motion file.")
parser.add_argument("--num_envs", type=int, default=1, help="Use 1 env for debugging.")
parser.add_argument("--print_every", type=int, default=30, help="Print interval in sim steps.")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# clear hydra args
sys.argv = [sys.argv[0]] + hydra_args

# launch app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -------------------------
# imports after app launch
# -------------------------
import gymnasium as gym
import torch
import omni.usd
from pxr import UsdGeom, Gf

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.envs import (
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
)

# register task
import whole_body_tracking.tasks  # noqa: F401


def find_first_matching_prim(stage, candidates):
    """Return the first existing prim path from a list of candidate strings."""
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        for c in candidates:
            if c in p:
                return prim
    return None


def get_world_translation(prim):
    """Get world position of a prim."""
    mat = omni.usd.get_world_transform_matrix(prim)
    return mat.ExtractTranslation()


def get_or_add_translate_op(xformable):
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            return op
    return xformable.AddTranslateOp()


def create_marker(stage, path, color=(1.0, 0.0, 0.0), radius=0.08):
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(radius)
    sphere.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return sphere.GetPrim()


def set_marker_position(prim, pos):
    xform = UsdGeom.Xformable(prim)
    op = get_or_add_translate_op(xform)
    op.Set(Gf.Vec3d(pos[0], pos[1], pos[2]))


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg):
    # set num envs
    env_cfg.scene.num_envs = args_cli.num_envs

    # set motion file
    motion_path = pathlib.Path(args_cli.motion_file).resolve()
    if not motion_path.exists():
        raise FileNotFoundError(f"Motion file not found: {motion_path}")
    env_cfg.commands.motion.motion_file = str(motion_path)

    # build env
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if not args_cli.headless else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    obs, _ = env.reset()

    # stage
    stage = omni.usd.get_context().get_stage()

    # --- 尝试寻找 env_0 下的 robot 和 terrain
    robot_prim = find_first_matching_prim(
        stage,
        [
            "/env_0/Robot",
            "/envs/env_0/Robot",
            "/World/envs/env_0/Robot",
        ],
    )
    terrain_prim = find_first_matching_prim(
        stage,
        [
            "/env_0/terrain",
            "/envs/env_0/terrain",
            "/World/envs/env_0/terrain",
        ],
    )

    if robot_prim is None:
        print("[ERROR] Could not find robot prim for env_0.")
        print("Check your robot prim path.")
        env.close()
        return

    if terrain_prim is None:
        print("[ERROR] Could not find terrain prim for env_0.")
        print("Check your obstacles prim_path and whether terrain.usd is actually loaded.")
        env.close()
        return

    print(f"[INFO] Robot prim   : {robot_prim.GetPath()}")
    print(f"[INFO] Terrain prim : {terrain_prim.GetPath()}")

    # create markers
    robot_marker = create_marker(stage, "/World/debug_robot_marker", color=(1.0, 0.0, 0.0), radius=0.10)
    terrain_marker = create_marker(stage, "/World/debug_terrain_marker", color=(0.0, 1.0, 0.0), radius=0.10)

    # zero action
    action_dim = env.action_space.shape[-1]
    zero_action = torch.zeros((env.unwrapped.num_envs, action_dim), device=env.unwrapped.device)

    step = 0
    while simulation_app.is_running():
        
        obs, rew, terminated, truncated, info = env.step(zero_action)

        # read positions
        robot_pos = get_world_translation(robot_prim)
        terrain_pos = get_world_translation(terrain_prim)

        # move markers
        set_marker_position(robot_marker, robot_pos)
        set_marker_position(terrain_marker, terrain_pos)

        # print positions
        if step % args_cli.print_every == 0:
            dx = robot_pos[0] - terrain_pos[0]
            dy = robot_pos[1] - terrain_pos[1]
            dz = robot_pos[2] - terrain_pos[2]
            print(
                f"[STEP {step:05d}] "
                f"robot=({robot_pos[0]: .3f}, {robot_pos[1]: .3f}, {robot_pos[2]: .3f})  "
                f"terrain=({terrain_pos[0]: .3f}, {terrain_pos[1]: .3f}, {terrain_pos[2]: .3f})  "
                f"delta=({dx: .3f}, {dy: .3f}, {dz: .3f})"
            )

        # reset if needed
        if terminated.any() or truncated.any():
            env.reset()

        step += 1
        time.sleep(0.02)  # 让你看清楚，调试用

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()