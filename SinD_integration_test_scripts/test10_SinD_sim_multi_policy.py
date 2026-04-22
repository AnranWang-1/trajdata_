"""
SinD Simulation with Multi-Policy (Ego: ASAPRL, Others: Diffusion Model)

This script demonstrates:
1. Loading SinD dataset
2. Ego agent controlled by ASAPRL policy
3. Non-ego agents controlled by Diffusion Model
4. Closed-loop simulation with heterogeneous policies

Usage:
    python examples/SinD_sim_multi_policy.py

Note: Requires diffusion model checkpoint.
      Set DIFFUSER_CKPT_PATH environment variable or modify the script.
"""

import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange, tqdm

from trajdata import AgentBatch, AgentType, UnifiedDataset
from trajdata.data_structures.scene_metadata import Scene
from trajdata.data_structures.state import StateArray
from trajdata.simulation import SimulationScene
from trajdata.visualization.vis import plot_agent_batch, plot_all_agents, plot_all_agents_with_map, plot_trajectory_with_history


# Import policy module
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

# Set BATCH_TYPE for tbsim (required for DiffuserModel)
try:
    from tbsim.utils.batch_utils import set_global_batch_type
    set_global_batch_type("trajdata")
except ImportError:
    pass

from policy import (
    ASAPRLPolicy,
    MultiPolicyManager,
    PolicyType,
    DiffuserPolicy,
    HAS_DIFFUSER,
    select_ego_from_scene,
    EgoSelectionStrategy,
)


def main():
    # ==================== Configuration ====================
    sind_data_dir = Path("/data/SinD_pkl")
    selected_location = "tj"  # Options: "tj", "cc", "cqNR", "cqIR", "xasl", "cqR"

    # Simulation settings
    max_scenes = 3
    max_steps_per_scene = 200
    ego_strategy = EgoSelectionStrategy.LONGEST_TRAJECTORY

    # ASAPRL parameters
    target_speed = 5.0  # m/s
    horizon = 3.0  # seconds

    # Diffuser parameters
    diffuser_horizon = 52
    diffuser_n_timesteps = 100  # Reduced from 1000 for speed

    # Checkpoint paths (use policy/ckpt directory)
    asaprl_ckpt_path = os.environ.get(
        "ASAPRL_CKPT_PATH",
        str(Path(__file__).parent.parent / "policy" / "ckpt" / "ckpt_best_iter497000_step417741440.pth.tar")
    )
    diffuser_ckpt_path = os.environ.get(
        "DIFFUSER_CKPT_PATH",
        str(Path(__file__).parent.parent / "policy" / "ckpt" / "v2.0.ckpt")
    )

    # History and future
    history_sec = (2.0, 2.0)
    future_sec = (4.0, 4.0)

    # Output
    output_base = Path("output")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = output_base / f"sind_multi_policy_{selected_location}" / timestamp
    (output_dir / "scenes").mkdir(parents=True, exist_ok=True)
    (output_dir / "summary").mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SinD Simulation with Multi-Policy")
    print("=" * 60)
    print(f"Location: {selected_location}")
    print(f"Ego selection: {ego_strategy.value}")
    print(f"Ego policy: ASAPRL")
    print(f"Agents policy: {'Diffusion Model' if HAS_DIFFUSER else 'Ground Truth'}")
    print(f"Output: {output_dir}")
    print()

    # ==================== Load Dataset ====================
    print("[1/4] Loading SinD dataset...")

    # Map parameters
    raster_map_params = {
        "px_per_m": 12,
        "map_size_px": 224,
        "offset_frac_xy": (-0.5, 0.0),
    }

    dataset = UnifiedDataset(
        desired_data=[f"sind-{selected_location}"],
        data_dirs={"sind": str(sind_data_dir)},
        only_types=[AgentType.VEHICLE],
        agent_interaction_distances=defaultdict(lambda: 50.0),
        desired_dt=0.1,
        centric="agent",
        history_sec=history_sec,
        future_sec=future_sec,
        incl_raster_map=True,
        raster_map_params=raster_map_params,
        verbose=True,
        num_workers=0,
        vector_map_params={
            "collate": True,  # Include vector map in batch
            "incl_road_lanes": True,
            "incl_road_areas": False,
            "incl_ped_crosswalks": True,  # Include crosswalks for Lanelet2
            "incl_ped_walkways": False,
        },
    )

    # ==================== Initialize Policies ====================
    print("\n[2/4] Initializing policies...")

    # Ego policy (ASAPRL)
    ego_policy = ASAPRLPolicy(
        dt=0.1,
        target_speed=target_speed,
        horizon=horizon,
        ckpt_path=asaprl_ckpt_path,
        use_risk_idm=True,
    )
    print(f"  ASAPRL policy initialized (ckpt: {asaprl_ckpt_path})")

    # Agents policy (Diffusion Model or None for ground truth)
    agents_policy = None
    if HAS_DIFFUSER:
        try:
            import torch
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            agents_policy = DiffuserPolicy(
                device=device,
                ckpt_path=diffuser_ckpt_path,
                num_samp=1,
                horizon=diffuser_horizon,
                n_timesteps=diffuser_n_timesteps,
            )
            print(f"  Diffuser policy initialized (ckpt: {diffuser_ckpt_path})")
        except Exception as e:
            print(f"  Warning: Failed to initialize DiffuserPolicy: {e}")
            print(f"  Non-ego agents will use ground truth.")

    # Create multi-policy manager
    policy_manager = MultiPolicyManager(
        ego_policy=ego_policy,
        agents_policy=agents_policy,
        default_policy_type=PolicyType.GROUND_TRUTH,
        dt=0.1,
    )

    # ==================== Simulation Loop ====================
    all_metrics = []
    scenes = list(dataset.scenes())
    total_scenes = min(max_scenes, len(scenes))

    print(f"\n[3/4] Simulating {total_scenes} scenes...")

    for scene_idx in tqdm(range(total_scenes), desc="Scenes"):
        scene = dataset.get_scene(scene_idx)

        # Select ego agent
        ego_agent, ego_local_idx = select_ego_from_scene(scene, ego_strategy)
        print(f"\n  Scene {scene_idx}: {scene.name}")
        print(f"  Selected ego: {ego_agent.name}")

        # Initialize simulation
        init_timestep = min(int(history_sec[0] / 0.1) + 10, scene.length_timesteps // 2)

        sim_scene = SimulationScene(
            env_name=f"sind_multi_{selected_location}",
            scene_name=f"sim_{scene_idx:03d}",
            scene=scene,
            dataset=dataset,
            init_timestep=init_timestep,
            freeze_agents=True,
        )

        # Reset and get initial observation
        obs = sim_scene.reset()

        # Find ego index in observation
        ego_idx = None
        for idx, name in enumerate(obs.agent_name):
            if name == ego_agent.name:
                ego_idx = idx
                break

        if ego_idx is None:
            print(f"  Ego not found in observation, skipping")
            continue

        # Reset policy manager
        policy_manager.reset(obs, ego_idx)

        # Metrics tracking
        scene_metrics = {
            "scene_idx": scene_idx,
            "scene_name": scene.name,
            "ego_agent": ego_agent.name,
            "init_timestep": init_timestep,
            "velocities": [],
            "positions": [],
            "num_agents": len(obs.agent_name),
        }

        # Simulation loop
        remaining_steps = sim_scene.scene.length_timesteps - init_timestep
        sim_steps = min(max_steps_per_scene, remaining_steps)

        for t in trange(sim_steps, desc=f"  Sim", leave=False):
            # Get actions from multi-policy manager
            use_diffuser = agents_policy is not None
            actions = policy_manager.get_actions(obs, ego_idx, use_diffuser_for_agents=use_diffuser)

            # Step simulation
            obs = sim_scene.step(actions)

            # Record metrics
            scene_metrics["velocities"].append(ego_policy.state.velocity)
            # Get ego position from world transform
            ego_from_world = obs.agents_from_world_tf[ego_idx].cpu().numpy()
            world_from_ego = np.linalg.inv(ego_from_world)
            ego_pos = world_from_ego[:2, 2]
            scene_metrics["positions"].append(ego_pos.tolist())

        all_metrics.append(scene_metrics)

        # Save visualization
        scene_output_dir = output_dir / "scenes" / f"scene_{scene_idx:03d}"
        scene_output_dir.mkdir(parents=True, exist_ok=True)

        # Plot final state - All agents view with map
        fig, ax = plt.subplots(figsize=(12, 12))
        plot_all_agents_with_map(
            obs, ego_idx, ax=ax, show=False, close=False,
            title=f"Scene {scene_idx} - Ego: {ego_agent.name} (Multi-Policy)"
        )
        fig.savefig(scene_output_dir / "final_state_all.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Plot trajectory history
        fig, ax = plt.subplots(figsize=(12, 12))
        plot_trajectory_with_history(
            obs, ego_idx, scene_metrics["positions"], ax=ax, show=False, close=False,
            title=f"Scene {scene_idx} - Ego Trajectory (Multi-Policy)"
        )
        fig.savefig(scene_output_dir / "trajectory_history.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Plot velocity profile
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(scene_metrics["velocities"], label="Ego Velocity")
        ax.axhline(y=target_speed, color='r', linestyle='--', label="Target Speed")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Velocity (m/s)")
        ax.set_title("Ego Vehicle Velocity Profile")
        ax.legend()
        ax.grid(True)
        fig.savefig(scene_output_dir / "velocity_profile.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

    # ==================== Save Summary ====================
    print(f"\n[4/4] Saving summary...")

    summary = {
        "config": {
            "dataset": "sind",
            "location": selected_location,
            "ego_selection_strategy": ego_strategy.value,
            "ego_policy": "ASAPRL",
            "agents_policy": "Diffuser" if HAS_DIFFUSER else "GroundTruth",
            "target_speed": target_speed,
            "horizon": horizon,
            "history_sec": history_sec[0],
            "future_sec": future_sec[0],
            "max_scenes": max_scenes,
            "max_steps_per_scene": max_steps_per_scene,
            "timestamp": timestamp,
        },
        "scenes": all_metrics,
    }

    summary_path = output_dir / "summary" / "simulation_results.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # ==================== Done ====================
    print("\nSimulation complete!")
    print(f"  Scenes simulated: {len(all_metrics)}")
    print(f"  Results saved to: {output_dir}")
    print()

    # Print statistics
    if all_metrics:
        all_velocities = []
        for m in all_metrics:
            all_velocities.extend(m["velocities"])
        if all_velocities:
            print(f"  Average ego velocity: {np.mean(all_velocities):.2f} m/s")
            print(f"  Max ego velocity: {np.max(all_velocities):.2f} m/s")


if __name__ == "__main__":
    main()
