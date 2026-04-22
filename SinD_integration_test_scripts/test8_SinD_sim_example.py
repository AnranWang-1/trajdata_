"""
SinD Open-Loop Simulation Example

This script demonstrates open-loop simulation with SinD dataset:
1. Load SinD dataset (specified location)
2. Run simulation with freeze_agents=True (ground truth replay)
3. Calculate ADE/FDE metrics
4. Save visualizations and statistics to output directory

Usage:
    python examples/SinD_sim_example.py

Output structure:
    output/
    └── sind_sim_{location}/
        └── {timestamp}/
            ├── scenes/
            │   └── scene_{idx}/
            │       └── trajectory_{agent_idx}.png
            ├── stats/
            │   └── scene_{idx}_stats.png
            └── summary/
                └── metrics_summary.json
"""

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange, tqdm

from trajdata import AgentBatch, AgentType, UnifiedDataset
from trajdata.data_structures.scene_metadata import Scene
from trajdata.data_structures.state import StateArray
from trajdata.simulation import SimulationScene, sim_metrics, sim_stats
from trajdata.visualization.vis import plot_agent_batch, plot_all_agents_with_map, plot_trajectory_with_history


def main():
    # ==================== Configuration ====================
    sind_data_dir = Path("/data/SinD_pkl")
    selected_location = "tj"  # Options: "tj", "cc", "cqNR", "cqIR", "xasl", "cqR"

    # Simulation limits
    max_scenes = 3          # Maximum number of scenes to simulate (None = all)
    max_steps_per_scene = 200  # Maximum simulation steps per scene (None = all)
    agents_to_plot = 4      # Number of agents to visualize per scene

    # History and future settings
    history_sec = (2.0, 2.0)  # 2 seconds of history
    future_sec = (4.0, 4.0)   # 4 seconds of future

    # ==================== Output Directory ====================
    output_base = Path("output")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = output_base / f"sind_sim_{selected_location}" / timestamp

    # Create directory structure
    (output_dir / "scenes").mkdir(parents=True, exist_ok=True)
    (output_dir / "stats").mkdir(parents=True, exist_ok=True)
    (output_dir / "summary").mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SinD Open-Loop Simulation")
    print("=" * 60)
    print(f"Location: {selected_location}")
    print(f"Output directory: {output_dir}")
    print(f"Max scenes: {max_scenes if max_scenes else 'All'}")
    print(f"Max steps per scene: {max_steps_per_scene if max_steps_per_scene else 'All'}")
    print()

    # ==================== Load Dataset ====================
    print("[1/4] Loading SinD dataset...")
    dataset = UnifiedDataset(
        desired_data=[f"sind-{selected_location}"],
        data_dirs={"sind": str(sind_data_dir)},
        only_types=[AgentType.VEHICLE],
        agent_interaction_distances=defaultdict(lambda: 50.0),
        desired_dt=0.1,  # SinD is 10Hz
        centric="agent",
        history_sec=history_sec,
        future_sec=future_sec,
        incl_vector_map=True,
        vector_map_params={
            "collate": True,
            "incl_road_lanes": True,
            "incl_road_areas": False,
            "incl_ped_crosswalks": True,
            "incl_ped_walkways": False,
        },
        raster_map_params={
            "px_per_m": 12,
            "map_size_px": 224,
            "offset_frac_xy": (-0.5, 0.0),
            "use_lanelet2_maps": True
        },
        verbose=True,
        num_workers=0,  # Single-threaded for stability
    )

    # Metrics
    ade = sim_metrics.ADE()
    fde = sim_metrics.FDE()

    # ==================== Simulation Loop ====================
    sim_env_name = f"sind_{selected_location}_sim"
    all_sim_scenes: List[Scene] = list()
    all_metrics: List[Dict] = list()

    scenes = list(dataset.scenes())
    total_scenes = min(max_scenes, len(scenes)) if max_scenes else len(scenes)

    print(f"\n[2/4] Found {len(scenes)} scenes, simulating {total_scenes}")

    for scene_idx, desired_scene in enumerate(tqdm(scenes[:total_scenes], desc="Scenes")):
        scene_name = desired_scene.name
        scene_length = desired_scene.length_timesteps

        # Create scene output directory
        scene_output_dir = output_dir / "scenes" / f"scene_{scene_idx:03d}"
        scene_output_dir.mkdir(parents=True, exist_ok=True)

        # Create simulation scene
        # Need init_timestep large enough to have history data
        init_timestep = min(int(history_sec[0] / 0.1) + 10, scene_length // 2)

        try:
            sim_scene = SimulationScene(
                env_name=sim_env_name,
                scene_name=f"sim_scene_{scene_idx:03d}",
                scene=desired_scene,
                dataset=dataset,
                init_timestep=init_timestep,
                freeze_agents=True,  # Open-loop: agents follow ground truth
            )
        except ValueError as e:
            print(f"  Skipping scene {scene_idx}: {e}")
            continue

        # Statistics
        vel_hist = sim_stats.VelocityHistogram(bins=np.linspace(0, 40, 41))
        lon_acc_hist = sim_stats.LongitudinalAccHistogram(bins=np.linspace(-10, 10, 21))
        lat_acc_hist = sim_stats.LateralAccHistogram(bins=np.linspace(-10, 10, 21))
        jerk_hist = sim_stats.JerkHistogram(
            bins=np.linspace(-40, 40, 41), dt=sim_scene.scene.dt
        )

        # Reset simulation
        obs = sim_scene.reset()

        # Calculate simulation steps
        remaining_steps = sim_scene.scene.length_timesteps - init_timestep
        sim_steps = min(max_steps_per_scene, remaining_steps) if max_steps_per_scene else remaining_steps

        # Metrics for this scene
        scene_ade_list = []
        scene_fde_list = []

        # Simulation time loop
        for t in trange(1, sim_steps, desc=f"  Scene {scene_idx}", leave=False):
            new_xyzh_dict: Dict[str, StateArray] = dict()

            for agent_idx, agent_name in enumerate(obs.agent_name):
                # Get current state
                curr_yaw = obs.curr_agent_state[agent_idx].heading.item()
                curr_pos = obs.curr_agent_state[agent_idx].position.numpy()

                # Rotation matrix: agent frame -> world frame
                world_from_agent = np.array(
                    [
                        [np.cos(curr_yaw), -np.sin(curr_yaw)],
                        [np.sin(curr_yaw), np.cos(curr_yaw)],
                    ]
                )

                next_state = np.zeros((4,))

                # Use ground truth next position (open-loop baseline)
                if obs.agent_fut_len[agent_idx] >= 1:
                    fut_pos_agent = obs.agent_fut[agent_idx, 0].position.numpy()
                    fut_pos_world = fut_pos_agent @ world_from_agent.T + curr_pos
                    fut_heading = obs.agent_fut[agent_idx, 0].heading.item()

                    next_state[:2] = fut_pos_world
                    next_state[2] = 0  # z
                    next_state[3] = curr_yaw + fut_heading  # heading
                else:
                    # No future data, stay in place
                    next_state[:2] = curr_pos
                    next_state[2] = 0
                    next_state[3] = curr_yaw

                new_xyzh_dict[agent_name] = StateArray.from_array(next_state, "x,y,z,h")

            # Step simulation
            obs = sim_scene.step(new_xyzh_dict)

            # Calculate metrics
            metrics = sim_scene.get_metrics([ade, fde])

            if metrics['ade']:
                scene_ade_list.append(np.mean(list(metrics['ade'].values())))
                scene_fde_list.append(np.mean(list(metrics['fde'].values())))

        # Calculate average metrics for this scene
        avg_ade = np.mean(scene_ade_list) if scene_ade_list else 0.0
        avg_fde = np.mean(scene_fde_list) if scene_fde_list else 0.0

        # Save metrics
        scene_metrics = {
            "scene_idx": scene_idx,
            "scene_name": scene_name,
            "location": selected_location,
            "init_timestep": init_timestep,
            "sim_steps": sim_steps,
            "num_agents": len(sim_scene.agents),
            "avg_ade": float(avg_ade),
            "avg_fde": float(avg_fde),
        }
        all_metrics.append(scene_metrics)

        # Calculate statistics
        stats = sim_scene.get_stats([vel_hist, lon_acc_hist, lat_acc_hist, jerk_hist])

        # ==================== Save Visualizations ====================
        # Plot final state - All agents view with map
        fig, ax = plt.subplots(figsize=(12, 12))
        plot_all_agents_with_map(
            obs, ego_idx=0, ax=ax, show=False, close=False,
            title=f"Scene {scene_idx} - All Agents (Open-Loop)"
        )
        fig.savefig(scene_output_dir / "final_state_all.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Save trajectory plots for individual agents
        num_agents_to_save = min(agents_to_plot, len(obs.agent_name))
        for agent_idx in range(num_agents_to_save):
            fig, ax = plt.subplots(figsize=(8, 8))
            plot_agent_batch(obs, agent_idx, ax=ax, show=False, close=False)
            agent_name = obs.agent_name[agent_idx]
            ax.set_title(f"Scene {scene_idx} - Agent {agent_name}")

            fig_path = scene_output_dir / f"trajectory_{agent_idx}.png"
            fig.savefig(fig_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

        # Save statistics plot
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        stat_names = ['velocity', 'lon_accel', 'lat_accel', 'jerk']

        for ax, stat_name in zip(axes.flat, stat_names):
            if stat_name in stats:
                gt_hist, gt_bins = stats[stat_name]['gt']
                sim_hist, sim_bins = stats[stat_name]['sim']

                ax.bar(gt_bins[:-1], gt_hist, width=np.diff(gt_bins), alpha=0.5, label='Ground Truth')
                ax.bar(sim_bins[:-1], sim_hist, width=np.diff(sim_bins), alpha=0.5, label='Simulated')
                ax.set_title(stat_name.replace('_', ' ').title())
                ax.legend()

        plt.suptitle(f"Scene {scene_idx} Statistics", fontsize=14, fontweight='bold')
        plt.tight_layout()
        stats_path = output_dir / "stats" / f"scene_{scene_idx:03d}_stats.png"
        fig.savefig(stats_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Finalize and save simulation
        sim_scene.finalize()
        sim_scene.save()
        all_sim_scenes.append(sim_scene.scene)

    # ==================== Save Summary ====================
    print(f"\n[3/4] Saving summary...")

    # Calculate overall statistics
    if all_metrics:
        overall_ade = np.mean([m['avg_ade'] for m in all_metrics])
        overall_fde = np.mean([m['avg_fde'] for m in all_metrics])
    else:
        overall_ade = 0.0
        overall_fde = 0.0

    summary = {
        "config": {
            "dataset": "sind",
            "location": selected_location,
            "history_sec": history_sec[0],
            "future_sec": future_sec[0],
            "desired_dt": 0.1,
            "max_scenes": max_scenes,
            "max_steps_per_scene": max_steps_per_scene,
            "timestamp": timestamp,
        },
        "overall_metrics": {
            "total_scenes": len(all_metrics),
            "avg_ade": float(overall_ade),
            "avg_fde": float(overall_fde),
        },
        "scene_metrics": all_metrics,
    }

    # Save JSON summary
    summary_path = output_dir / "summary" / "metrics_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save simulation scenes list
    dataset.env_cache.save_env_scenes_list(sim_env_name, all_sim_scenes)

    # ==================== Done ====================
    print("\n[4/4] Simulation complete!")
    print(f"  Total scenes simulated: {len(all_metrics)}")
    print(f"  Average ADE: {overall_ade:.4f} m")
    print(f"  Average FDE: {overall_fde:.4f} m")
    print(f"  Output saved to: {output_dir}")
    print(f"  Summary JSON: {summary_path}")
    print()
    print("Output structure:")
    print(f"  {output_dir}/")
    print("    ├── scenes/")
    print("    │   └── scene_xxx/")
    print("    │       └── trajectory_x.png")
    print("    ├── stats/")
    print("    │   └── scene_xxx_stats.png")
    print("    └── summary/")
    print("        └── metrics_summary.json")


if __name__ == "__main__":
    main()