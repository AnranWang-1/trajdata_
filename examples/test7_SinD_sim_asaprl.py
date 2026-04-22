"""
SinD Simulation with ASAPRL Policy

This script demonstrates:
1. Loading SinD dataset (which has no designated ego vehicle)
2. Selecting an ego agent using different strategies
3. Running closed-loop simulation with ASAPRL policy
4. Evaluating and visualizing results

Usage:
    python examples/SinD_sim_asaprl.py

Note: ASAPRL requires a pretrained prior network checkpoint.
      Set the CKPT_PATH environment variable or modify the script.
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
from trajdata.visualization.vis import plot_agent_batch, plot_all_agents, plot_trajectory_with_history, plot_all_agents_with_map


# Import policy module
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from policy import ASAPRLPolicy, select_ego_from_scene, EgoSelectionStrategy


def main():
    # ==================== Configuration ====================
    sind_data_dir = Path("/data/SinD_pkl")
    selected_location = "tj"  # Options: "tj", "cc", "cqNR", "cqIR", "xasl", "cqR"

    # Simulation settings
    max_scenes = 3
    max_steps_per_scene = 200
    ego_strategy = EgoSelectionStrategy.LONGEST_TRAJECTORY

    # ASAPRL parameters
    target_speed = 3.0  # m/s
    horizon = 3.0  # seconds

    # Prior network checkpoint path
    # Set via environment variable or use default
    # ckpt_path = os.environ.get(
    #     "ASAPRL_CKPT_PATH",
    #     str(Path(__file__).parent.parent / "ckpt" / "asaprl_prior.pth.tar")
    # )
    ckpt_path= '/home/an/trajdata/policy/ckpt/ckpt_best_iter497000_step417741440.pth.tar'

    # History and future
    history_sec = (2.0, 2.0)
    future_sec = (4.0, 4.0)

    # Output
    output_base = Path("output")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = output_base / f"sind_asaprl_{selected_location}" / timestamp
    (output_dir / "scenes").mkdir(parents=True, exist_ok=True)
    (output_dir / "summary").mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SinD Simulation with ASAPRL Policy")
    print("=" * 60)
    print(f"Location: {selected_location}")
    print(f"Ego selection: {ego_strategy.value}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Output: {output_dir}")
    print()

    # Check checkpoint existence
    if not Path(ckpt_path).exists():
        print(f"WARNING: Checkpoint not found at {ckpt_path}")
        print("ASAPRL will use random weights. Set ASAPRL_CKPT_PATH environment variable to use pretrained model.")
        print()

    # ==================== Load Dataset ====================
    print("[1/4] Loading SinD dataset...")

    # Map parameters - match ORCA/ASAPRL training config
    raster_map_params = {
        "px_per_m": 12,  # 12 pixels per meter
        "map_size_px": 224,  # 224x224 map
        "offset_frac_xy": (-0.5, 0.0),  # ego position offset
        "use_lanelet2_maps": True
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
        incl_raster_map=True,  # Enable map generation
        incl_vector_map=True,  # Enable vector map for visualization
        vector_map_params={
            "collate": True,  # Include vector map in batch
            "incl_road_lanes": True,
            "incl_road_areas": False,
            "incl_ped_crosswalks": True,  # Include crosswalks for Lanelet2
            "incl_ped_walkways": False,
        },
        raster_map_params=raster_map_params,
        rebuild_cache=False,  # Use cached data if available
        verbose=True,
        num_workers=0,
    )

    # ==================== Simulation Loop ====================
    all_metrics = []
    scenes = list(dataset.scenes())
    total_scenes = min(max_scenes, len(scenes))

    print(f"\n[2/4] Simulating {total_scenes} scenes...")

    for scene_idx in tqdm(range(total_scenes), desc="Scenes"):
        scene = dataset.get_scene(scene_idx)

        # Select ego agent (SinD has no designated ego)
        ego_agent, ego_local_idx = select_ego_from_scene(scene, ego_strategy)
        print(f"\n  Scene {scene_idx}: {scene.name}")
        print(f"  Selected ego: {ego_agent.name} (trajectory: {ego_agent.first_timestep} -> {ego_agent.last_timestep})")

        # Initialize simulation
        init_timestep = min(int(history_sec[0] / 0.1) + 10, scene.length_timesteps // 2)

        sim_scene = SimulationScene(
            env_name=f"sind_asaprl_{selected_location}",
            scene_name=f"sim_{scene_idx:03d}",
            scene=scene,
            dataset=dataset,
            init_timestep=init_timestep,
            freeze_agents=True,  # Open-loop: others follow ground truth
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

        # Initialize ASAPRL policy
        policy = ASAPRLPolicy(
            dt=0.1,
            target_speed=target_speed,
            horizon=horizon,
            ckpt_path=ckpt_path,
            use_risk_idm=True,  # Enable RiskIDM safety layer
        )
        policy.reset(obs, ego_idx)

        # Metrics tracking
        scene_metrics = {
            "scene_idx": scene_idx,
            "scene_name": scene.name,
            "ego_agent": ego_agent.name,
            "init_timestep": init_timestep,
            "velocities": [],
            "accelerations": [],
            "positions": [],
            "headings": [],
            "min_ttcs": [],
        }

        # Simulation loop
        remaining_steps = sim_scene.scene.length_timesteps - init_timestep
        sim_steps = min(max_steps_per_scene, remaining_steps)

        for t in trange(sim_steps, desc=f"  Sim", leave=False):
            # Get action from ASAPRL policy
            action = policy.get_action(obs, ego_idx)  # [x, y, heading]

            # Build state dict for all agents
            new_xyzh_dict = {}
            for idx, name in enumerate(obs.agent_name):
                if idx == ego_idx:
                    # Ego uses policy action
                    next_state = np.zeros(4)
                    next_state[:2] = action[:2]
                    next_state[2] = 0  # z
                    next_state[3] = action[2]  # heading
                else:
                    # Other agents follow ground truth
                    # Use agents_from_world_tf to get correct world position/heading
                    # (curr_agent_state is the centered agent's state, not each agent's)
                    agent_from_world = obs.agents_from_world_tf[idx].cpu().numpy()
                    world_from_agent = np.linalg.inv(agent_from_world)
                    curr_pos = world_from_agent[:2, 2]
                    curr_yaw = np.arctan2(world_from_agent[1, 0], world_from_agent[0, 0])

                    if obs.agent_fut_len[idx] >= 1:
                        # Get next position from future
                        fut_pos_agent = obs.agent_fut[idx, 0].position.numpy()
                        fut_pos_world = fut_pos_agent @ world_from_agent[:2, :2].T + curr_pos
                        fut_heading = obs.agent_fut[idx, 0].heading.item()

                        next_state = np.zeros(4)
                        next_state[:2] = fut_pos_world
                        next_state[2] = 0
                        next_state[3] = curr_yaw + fut_heading
                    else:
                        # No future, stay in place
                        next_state = np.array([curr_pos[0], curr_pos[1], 0, curr_yaw])

                new_xyzh_dict[name] = StateArray.from_array(next_state, "x,y,z,h")

            # Step simulation
            obs = sim_scene.step(new_xyzh_dict)

            # Record metrics
            scene_metrics["velocities"].append(policy.state.velocity)
            scene_metrics["accelerations"].append(policy.state.acceleration)
            # Record world positions - will be transformed to ego-centric during visualization
            scene_metrics["positions"].append(action[:2].tolist())
            scene_metrics["headings"].append(action[2])

        all_metrics.append(scene_metrics)

        # Save visualization
        scene_output_dir = output_dir / "scenes" / f"scene_{scene_idx:03d}"
        scene_output_dir.mkdir(parents=True, exist_ok=True)

        # Plot final state - All agents view with map
        fig, ax = plt.subplots(figsize=(12, 12))
        plot_all_agents_with_map(
            obs, ego_idx, ax=ax, show=False, close=False,
            title=f"Scene {scene_idx} - Ego: {ego_agent.name} (ASAPRL)"
        )
        fig.savefig(scene_output_dir / "final_state_all.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Plot trajectory history
        fig, ax = plt.subplots(figsize=(12, 12))
        plot_trajectory_with_history(
            obs, ego_idx, scene_metrics["positions"], ax=ax, show=False, close=False,
            title=f"Scene {scene_idx} - Ego Trajectory (ASAPRL)"
        )
        fig.savefig(scene_output_dir / "trajectory_history.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Plot velocity profile
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(scene_metrics["velocities"], label="Ego Velocity")
        ax.axhline(y=target_speed, color='r', linestyle='--', label="Target Speed")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Velocity (m/s)")
        ax.set_title("Ego Vehicle Velocity Profile (ASAPRL)")
        ax.legend()
        ax.grid(True)
        fig.savefig(scene_output_dir / "velocity_profile.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Plot acceleration profile
        if scene_metrics["accelerations"]:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(scene_metrics["accelerations"], label="Ego Acceleration")
            ax.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
            ax.set_xlabel("Timestep")
            ax.set_ylabel("Acceleration (m/s^2)")
            ax.set_title("Ego Vehicle Acceleration Profile")
            ax.legend()
            ax.grid(True)
            fig.savefig(scene_output_dir / "acceleration_profile.png", dpi=150, bbox_inches='tight')
            plt.close(fig)

    # ==================== Save Summary ====================
    print(f"\n[3/4] Saving summary...")

    summary = {
        "config": {
            "dataset": "sind",
            "location": selected_location,
            "ego_selection_strategy": ego_strategy.value,
            "target_speed": target_speed,
            "horizon": horizon,
            "history_sec": history_sec[0],
            "future_sec": future_sec[0],
            "max_scenes": max_scenes,
            "max_steps_per_scene": max_steps_per_scene,
            "timestamp": timestamp,
            "policy": "ASAPRL",
            "use_risk_idm": True,
        },
        "scenes": all_metrics,
    }

    summary_path = output_dir / "summary" / "simulation_results.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # ==================== Done ====================
    print("\n[4/4] Simulation complete!")
    print(f"  Scenes simulated: {len(all_metrics)}")
    print(f"  Results saved to: {output_dir}")
    print()

    # Print average velocity
    if all_metrics:
        all_velocities = []
        all_accelerations = []
        for m in all_metrics:
            all_velocities.extend(m["velocities"])
            all_accelerations.extend(m["accelerations"])
        if all_velocities:
            print(f"  Average ego velocity: {np.mean(all_velocities):.2f} m/s")
            print(f"  Max ego velocity: {np.max(all_velocities):.2f} m/s")
        if all_accelerations:
            print(f"  Average ego acceleration: {np.mean(all_accelerations):.2f} m/s^2")
            print(f"  Min ego acceleration: {np.min(all_accelerations):.2f} m/s^2")


if __name__ == "__main__":
    main()