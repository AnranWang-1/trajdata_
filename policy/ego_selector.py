"""
Ego agent selection utilities.

For datasets like SinD that don't have a designated ego vehicle,
we need to select one agent to act as the controlled vehicle.
"""

import random
from enum import Enum
from typing import List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from trajdata import AgentBatch


class EgoSelectionStrategy(Enum):
    """Strategy for selecting ego agent."""
    LONGEST_TRAJECTORY = "longest_trajectory"  # Select agent with longest trajectory
    FASTEST = "fastest"                          # Select agent with highest average speed
    RANDOM = "random"                            # Random selection
    FIRST = "first"                              # First agent in the list
    CENTERMOST = "centermost"                    # Agent closest to scene center


def select_ego_agent(
    agents_info: List[dict],
    strategy: EgoSelectionStrategy = EgoSelectionStrategy.LONGEST_TRAJECTORY,
    seed: Optional[int] = None
) -> Tuple[int, str]:
    """
    Select an ego agent from a list of candidates.

    Args:
        agents_info: List of agent info dictionaries with keys:
                     - 'name': agent name
                     - 'first_timestep': first timestep
                     - 'last_timestep': last timestep
                     - 'positions': array of positions (optional, for centermost)
                     - 'speeds': array of speeds (optional, for fastest)
        strategy: Selection strategy
        seed: Random seed for RANDOM strategy

    Returns:
        selected_idx: Index of the selected agent
        selected_name: Name of the selected agent
    """
    if len(agents_info) == 0:
        raise ValueError("No agents provided for ego selection")

    if len(agents_info) == 1:
        return 0, agents_info[0]['name']

    if strategy == EgoSelectionStrategy.LONGEST_TRAJECTORY:
        # Select agent with longest trajectory duration
        durations = [a['last_timestep'] - a['first_timestep'] for a in agents_info]
        selected_idx = int(np.argmax(durations))

    elif strategy == EgoSelectionStrategy.FASTEST:
        # Select agent with highest average speed
        speeds = [np.mean(a.get('speeds', [0])) for a in agents_info]
        selected_idx = int(np.argmax(speeds))

    elif strategy == EgoSelectionStrategy.RANDOM:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        selected_idx = random.randint(0, len(agents_info) - 1)

    elif strategy == EgoSelectionStrategy.FIRST:
        selected_idx = 0

    elif strategy == EgoSelectionStrategy.CENTERMOST:
        # Select agent closest to the center of all agents
        if all('positions' in a for a in agents_info):
            centers = [np.mean(a['positions'], axis=0) for a in agents_info]
            scene_center = np.mean(centers, axis=0)
            distances = [np.linalg.norm(c - scene_center) for c in centers]
            selected_idx = int(np.argmin(distances))
        else:
            # Fall back to first
            selected_idx = 0

    else:
        raise ValueError(f"Unknown ego selection strategy: {strategy}")

    return selected_idx, agents_info[selected_idx]['name']


def select_ego_from_obs(
    obs: "AgentBatch",
    strategy: EgoSelectionStrategy = EgoSelectionStrategy.LONGEST_TRAJECTORY,
    seed: Optional[int] = None
) -> Tuple[int, str]:
    """
    Select an ego agent from AgentBatch observation.

    Args:
        obs: AgentBatch observation
        strategy: Selection strategy
        seed: Random seed for RANDOM strategy

    Returns:
        ego_idx: Index of the selected ego agent
        ego_name: Name of the selected ego agent
    """
    agents_info = []

    for idx in range(len(obs.agent_name)):
        agent_info = {
            'name': obs.agent_name[idx],
            'first_timestep': 0,  # Will be computed from history
            'last_timestep': obs.agent_hist_len[idx].item() + obs.agent_fut_len[idx].item(),
        }

        # Add speeds if available
        if obs.agent_hist is not None:
            hist_vel = obs.agent_hist[idx, :, 3:5]  # vx, vy
            speeds = np.sqrt(hist_vel[:, 0]**2 + hist_vel[:, 1]**2)
            agent_info['speeds'] = speeds.numpy()

        agents_info.append(agent_info)

    return select_ego_agent(agents_info, strategy, seed)


def select_ego_from_scene(scene, strategy: EgoSelectionStrategy = EgoSelectionStrategy.LONGEST_TRAJECTORY):
    """
    Select an ego agent from a Scene object.

    Args:
        scene: Scene object with agents attribute
        strategy: Selection strategy

    Returns:
        ego_agent: Selected AgentMetadata
        ego_idx: Index of the selected agent
    """
    if len(scene.agents) == 0:
        raise ValueError(f"No agents in scene {scene.name}")

    if len(scene.agents) == 1:
        return scene.agents[0], 0

    agents_info = []
    for agent in scene.agents:
        agents_info.append({
            'name': agent.name,
            'first_timestep': agent.first_timestep,
            'last_timestep': agent.last_timestep,
        })

    selected_idx, _ = select_ego_agent(agents_info, strategy)

    return scene.agents[selected_idx], selected_idx