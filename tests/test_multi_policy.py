"""
Test script for multi-policy closed-loop simulation.

Tests:
1. ASAPRL policy for ego
2. Diffuser policy for non-ego agents
3. MultiPolicyManager integration

Usage:
    python tests/test_multi_policy.py
"""

import sys
from pathlib import Path

import torch
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Set BATCH_TYPE for tbsim (required for DiffuserModel)
try:
    from tbsim.utils.batch_utils import set_global_batch_type
    set_global_batch_type("trajdata")
except ImportError:
    pass

from policy import (
    ASAPRLPolicy,
    DiffuserPolicy,
    MultiPolicyManager,
    HAS_DIFFUSER,
    select_ego_from_scene,
    EgoSelectionStrategy,
)


def test_asaprl_policy():
    """Test ASAPRL policy initialization."""
    print("\n[1] Testing ASAPRL Policy...")

    ckpt_path = Path(__file__).parent.parent / "policy" / "ckpt" / "ckpt_best_iter497000_step417741440.pth.tar"

    if not ckpt_path.exists():
        print(f"  Warning: Checkpoint not found at {ckpt_path}")
        print("  Skipping ASAPRL test")
        return None

    try:
        policy = ASAPRLPolicy(
            dt=0.1,
            target_speed=15.0,
            horizon=3.0,
            ckpt_path=str(ckpt_path),
            use_risk_idm=True,
        )
        print(f"  ✓ ASAPRL policy initialized successfully")
        return policy
    except Exception as e:
        print(f"  ✗ Failed to initialize ASAPRL: {e}")
        return None


def test_diffuser_policy():
    """Test Diffuser policy initialization."""
    print("\n[2] Testing Diffuser Policy...")

    if not HAS_DIFFUSER:
        print("  ✗ DiffuserPolicy not available (missing tbsim.models.trace)")
        return None

    ckpt_path = Path(__file__).parent.parent / "policy" / "ckpt" / "v2.0.ckpt"

    if not ckpt_path.exists():
        print(f"  Warning: Checkpoint not found at {ckpt_path}")
        print("  Skipping Diffuser test")
        return None

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Using device: {device}")

        policy = DiffuserPolicy(
            device=device,
            ckpt_path=str(ckpt_path),
            num_samp=1,
            horizon=52,
            n_timesteps=100,  # Reduced for faster testing
        )
        print(f"  ✓ Diffuser policy initialized successfully")
        return policy
    except Exception as e:
        print(f"  ✗ Failed to initialize Diffuser: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_multi_policy_manager(ego_policy, agents_policy):
    """Test MultiPolicyManager."""
    print("\n[3] Testing MultiPolicyManager...")

    try:
        manager = MultiPolicyManager(
            ego_policy=ego_policy,
            agents_policy=agents_policy,
            dt=0.1,
        )
        print(f"  ✓ MultiPolicyManager initialized successfully")
        return manager
    except Exception as e:
        print(f"  ✗ Failed to initialize MultiPolicyManager: {e}")
        return None


def test_closed_loop_simulation():
    """Test closed-loop simulation with SinD dataset."""
    print("\n[4] Testing Closed-Loop Simulation...")

    from collections import defaultdict
    from trajdata import AgentType, UnifiedDataset
    from trajdata.simulation import SimulationScene

    # Check if SinD data exists
    sind_data_dir = Path("/data/SinD_pkl")
    if not sind_data_dir.exists():
        print(f"  Warning: SinD data not found at {sind_data_dir}")
        print("  Skipping closed-loop test")
        return

    try:
        # Load dataset
        print("  Loading SinD dataset...")
        dataset = UnifiedDataset(
            desired_data=["sind-tj"],
            data_dirs={"sind": str(sind_data_dir)},
            only_types=[AgentType.VEHICLE],
            agent_interaction_distances=defaultdict(lambda: 50.0),
            desired_dt=0.1,
            centric="agent",
            history_sec=(2.0, 2.0),
            future_sec=(4.0, 4.0),
            incl_raster_map=True,
            raster_map_params={
                "px_per_m": 12,
                "map_size_px": 224,
                "offset_frac_xy": (-0.5, 0.0),
            },
            verbose=False,
            num_workers=0,
        )
        print(f"  ✓ Dataset loaded: {len(list(dataset.scenes()))} scenes")

        # Get first scene
        scene = dataset.get_scene(0)
        print(f"  Scene: {scene.name}, length: {scene.length_timesteps} timesteps")

        # Select ego
        ego_agent, _ = select_ego_from_scene(scene, EgoSelectionStrategy.LONGEST_TRAJECTORY)
        print(f"  Ego: {ego_agent.name}")

        # Initialize simulation
        init_timestep = 20
        sim_scene = SimulationScene(
            env_name="test_multi_policy",
            scene_name="test_scene",
            scene=scene,
            dataset=dataset,
            init_timestep=init_timestep,
            freeze_agents=True,
        )

        # Reset and get observation
        obs = sim_scene.reset()
        print(f"  Observation: {len(obs.agent_name)} agents")

        # Find ego index
        ego_idx = None
        for idx, name in enumerate(obs.agent_name):
            if name == ego_agent.name:
                ego_idx = idx
                break

        if ego_idx is None:
            print("  ✗ Ego not found in observation")
            return

        print(f"  Ego index: {ego_idx}")

        # Initialize policies
        ego_policy = test_asaprl_policy()
        agents_policy = test_diffuser_policy()

        if ego_policy is None:
            print("  ✗ Ego policy not available, skipping simulation")
            return

        # Create manager
        manager = MultiPolicyManager(
            ego_policy=ego_policy,
            agents_policy=agents_policy,
            dt=0.1,
        )
        manager.reset(obs, ego_idx)

        # Print initial state
        print("\n  Initial agent states:")
        for idx, name in enumerate(obs.agent_name):
            curr_state = obs.curr_agent_state[idx]
            pos = curr_state.position.numpy()
            vel = curr_state.velocity.numpy()
            heading = curr_state.heading.item()
            speed = np.linalg.norm(vel)
            is_ego = " (EGO)" if idx == ego_idx else ""
            print(f"    Agent {name}{is_ego}: pos=({pos[0]:.1f}, {pos[1]:.1f}), speed={speed:.2f} m/s, heading={np.degrees(heading):.1f}°")

        # Run a few simulation steps
        print("\n  Running 10 simulation steps...")
        for t in range(10):
            actions = manager.get_actions(obs, ego_idx, use_diffuser_for_agents=(agents_policy is not None))
            obs = sim_scene.step(actions)

            ego_vel = ego_policy.state.velocity
            ego_pos = obs.curr_agent_state[ego_idx].position.numpy()
            print(f"\n    Step {t+1}:")
            print(f"      Ego: pos=({ego_pos[0]:.2f}, {ego_pos[1]:.2f}), vel={ego_vel:.2f} m/s")

            # Print non-ego agent states
            for idx, name in enumerate(obs.agent_name):
                if idx == ego_idx:
                    continue
                curr_state = obs.curr_agent_state[idx]
                pos = curr_state.position.numpy()
                vel = curr_state.velocity.numpy()
                speed = np.linalg.norm(vel)
                print(f"      Agent {name}: pos=({pos[0]:.2f}, {pos[1]:.2f}), speed={speed:.2f} m/s")

        # Show diffuser predictions if available
        if agents_policy is not None:
            print("\n  Diffuser predictions for non-ego agents:")
            agent_indices = [i for i in range(len(obs.agent_name)) if i != ego_idx]
            try:
                pred_actions = agents_policy.get_action_for_agent_batch(obs, agent_indices)
                for idx, action in pred_actions.items():
                    name = obs.agent_name[idx]
                    curr_pos = obs.curr_agent_state[idx].position.numpy()
                    print(f"    Agent {name}:")
                    print(f"      Current: ({curr_pos[0]:.2f}, {curr_pos[1]:.2f})")
                    print(f"      Predicted next: ({action[0]:.2f}, {action[1]:.2f}), heading={np.degrees(action[2]):.1f}°")
                    delta = np.linalg.norm(action[:2] - curr_pos)
                    print(f"      Step distance: {delta:.3f} m")
            except Exception as e:
                print(f"    Prediction failed: {e}")

        print("\n  ✓ Closed-loop simulation completed successfully!")

    except Exception as e:
        print(f"  ✗ Closed-loop simulation failed: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("=" * 60)
    print("Multi-Policy Test Suite")
    print("=" * 60)

    # Test individual policies
    ego_policy = test_asaprl_policy()
    agents_policy = test_diffuser_policy()

    # Test manager
    manager = test_multi_policy_manager(ego_policy, agents_policy)

    # Test closed-loop simulation
    test_closed_loop_simulation()

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"  ASAPRL Policy: {'✓' if ego_policy else '✗'}")
    print(f"  Diffuser Policy: {'✓' if agents_policy else '✗'}")
    print(f"  MultiPolicyManager: {'✓' if manager else '✗'}")
    print()


if __name__ == "__main__":
    main()
