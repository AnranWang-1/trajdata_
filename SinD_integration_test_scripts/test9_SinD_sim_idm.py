"""
SinD Simulation with RiskIDM Policy

This script demonstrates:
1. Loading SinD dataset (which has no designated ego vehicle)
2. Selecting an ego agent using different strategies
3. Running closed-loop simulation with RiskIDM policy
4. Evaluating and visualizing results

Usage:
    python examples/SinD_sim_idm.py
"""

import json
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
from trajdata.visualization.vis import plot_agent_batch, plot_all_agents_with_map, plot_trajectory_with_history

# Import policy module
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from policy import RiskIDMPolicy, select_ego_from_scene, EgoSelectionStrategy


def main():
    # ==================== Configuration ====================
    sind_data_dir = Path("/data/SinD_pkl")
    selected_location = "tj"  # Options: "tj", "cc", "cqNR", "cqIR", "xasl", "cqR"

    # Simulation settings
    max_scenes = 3
    max_steps_per_scene = 200
    ego_strategy = EgoSelectionStrategy.LONGEST_TRAJECTORY

    # IDM parameters
    desired_velocity = 15.0  # m/s
    max_acceleration = 5.0   # m/s^2

    # History and future
    history_sec = (2.0, 2.0)
    future_sec = (4.0, 4.0)

    # Output
    output_base = Path("output")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = output_base / f"sind_idm_{selected_location}" / timestamp
    (output_dir / "scenes").mkdir(parents=True, exist_ok=True)
    (output_dir / "summary").mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SinD Simulation with RiskIDM Policy")
    print("=" * 60)
    print(f"Location: {selected_location}")
    print(f"Ego selection: {ego_strategy.value}")
    print(f"Output: {output_dir}")
    print()

    # ==================== Load Dataset ====================
    print("[1/4] Loading SinD dataset...")
    dataset = UnifiedDataset(
        desired_data=[f"sind-{selected_location}"],
        data_dirs={"sind": str(sind_data_dir)},
        only_types=[AgentType.VEHICLE],
        agent_interaction_distances=defaultdict(lambda: 50.0),
        desired_dt=0.1,
        centric="agent",
        history_sec=history_sec,
        future_sec=future_sec,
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
            env_name=f"sind_idm_{selected_location}",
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

        # Initialize RiskIDM policy
        policy = RiskIDMPolicy(
            dt=0.1,
            desired_velocity=desired_velocity,
            max_acceleration=max_acceleration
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
        }

        # Simulation loop
        remaining_steps = sim_scene.scene.length_timesteps - init_timestep
        sim_steps = min(max_steps_per_scene, remaining_steps)

        for t in trange(sim_steps, desc=f"  Sim", leave=False):
            # Get action from RiskIDM policy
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
                    curr_yaw = obs.curr_agent_state[idx].heading.item()
                    curr_pos = obs.curr_agent_state[idx].position.numpy()

                    if obs.agent_fut_len[idx] >= 1:
                        # Get next position from future
                        world_from_agent = np.array([
                            [np.cos(curr_yaw), -np.sin(curr_yaw)],
                            [np.sin(curr_yaw), np.cos(curr_yaw)]
                        ])
                        fut_pos_agent = obs.agent_fut[idx, 0].position.numpy()
                        fut_pos_world = fut_pos_agent @ world_from_agent.T + curr_pos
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
            scene_metrics["positions"].append(action[:2].tolist())

        all_metrics.append(scene_metrics)

        # Save visualization
        scene_output_dir = output_dir / "scenes" / f"scene_{scene_idx:03d}"
        scene_output_dir.mkdir(parents=True, exist_ok=True)

        # Plot final state - All agents view with map
        fig, ax = plt.subplots(figsize=(12, 12))
        plot_all_agents_with_map(
            obs, ego_idx, ax=ax, show=False, close=False,
            title=f"Scene {scene_idx} - Ego: {ego_agent.name} (RiskIDM)"
        )
        fig.savefig(scene_output_dir / "final_state_all.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Plot trajectory history
        fig, ax = plt.subplots(figsize=(12, 12))
        plot_trajectory_with_history(
            obs, ego_idx, scene_metrics["positions"], ax=ax, show=False, close=False,
            title=f"Scene {scene_idx} - Ego Trajectory (RiskIDM)"
        )
        fig.savefig(scene_output_dir / "trajectory_history.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Plot velocity profile
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(scene_metrics["velocities"], label="Ego Velocity")
        ax.axhline(y=desired_velocity, color='r', linestyle='--', label="Desired Velocity")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Velocity (m/s)")
        ax.set_title("Ego Vehicle Velocity Profile")
        ax.legend()
        ax.grid(True)
        fig.savefig(scene_output_dir / "velocity_profile.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

    # ==================== Save Summary ====================
    print(f"\n[3/4] Saving summary...")

    summary = {
        "config": {
            "dataset": "sind",
            "location": selected_location,
            "ego_selection_strategy": ego_strategy.value,
            "desired_velocity": desired_velocity,
            "max_acceleration": max_acceleration,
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
    print("\n[4/4] Simulation complete!")
    print(f"  Scenes simulated: {len(all_metrics)}")
    print(f"  Results saved to: {output_dir}")
    print()

    # Print average velocity
    if all_metrics:
        all_velocities = []
        for m in all_metrics:
            all_velocities.extend(m["velocities"])
        if all_velocities:
            print(f"  Average ego velocity: {np.mean(all_velocities):.2f} m/s")
            print(f"  Max ego velocity: {np.max(all_velocities):.2f} m/s")


if __name__ == "__main__":
    main()