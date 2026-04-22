"""
TTC (Time-To-Collision) calculation utilities.
"""

import numpy as np
from typing import Tuple, Optional, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from trajdata import AgentBatch


def compute_ttc_simple(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    max_ttc: float = 10.0
) -> Tuple[float, Optional[np.ndarray]]:
    """
    Compute simplified TTC between two agents.

    Assumes constant velocity and checks if they will collide.

    Args:
        ego_pos: Ego position [x, y]
        ego_vel: Ego velocity [vx, vy]
        target_pos: Target position [x, y]
        target_vel: Target velocity [vx, vy]
        max_ttc: Maximum TTC to consider

    Returns:
        ttc: Time to collision (inf if no collision)
        collision_point: Estimated collision point [x, y] or None
    """
    rel_pos = target_pos - ego_pos
    rel_vel = target_vel - ego_vel

    distance = np.linalg.norm(rel_pos)

    if distance < 1e-6:
        return 0.0, ego_pos.copy()

    # Closing speed (positive means approaching)
    closing_speed = -np.dot(rel_vel, rel_pos / distance)

    if closing_speed <= 0:
        # Not approaching
        return float('inf'), None

    # Time to reach the target's current position
    ttc = distance / closing_speed

    if ttc > max_ttc:
        return float('inf'), None

    # Estimate collision point
    collision_point = ego_pos + ego_vel * ttc

    return ttc, collision_point


def compute_ttc_with_extent(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    ego_heading: float,
    ego_extent: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    target_heading: float,
    target_extent: np.ndarray,
    dt: float = 0.1,
    max_time: float = 10.0
) -> Tuple[float, Optional[np.ndarray]]:
    """
    Compute TTC considering vehicle extents (bounding boxes).

    Projects both vehicles forward in time and checks for overlap.

    Args:
        ego_pos: Ego position [x, y]
        ego_vel: Ego velocity [vx, vy]
        ego_heading: Ego heading angle (radians)
        ego_extent: Ego extent [length, width]
        target_pos: Target position [x, y]
        target_vel: Target velocity [vx, vy]
        target_heading: Target heading angle (radians)
        target_extent: Target extent [length, width]
        dt: Time step for simulation
        max_time: Maximum time to simulate

    Returns:
        ttc: Time to collision (inf if no collision)
        collision_point: Estimated collision point or None
    """
    num_steps = int(max_time / dt)

    for step in range(1, num_steps + 1):
        t = step * dt

        # Project positions
        ego_pos_t = ego_pos + ego_vel * t
        target_pos_t = target_pos + target_vel * t

        # Check bounding box overlap
        if _boxes_overlap(
            ego_pos_t, ego_heading, ego_extent,
            target_pos_t, target_heading, target_extent
        ):
            return t, (ego_pos_t + target_pos_t) / 2

    return float('inf'), None


def _boxes_overlap(
    pos1: np.ndarray, heading1: float, extent1: np.ndarray,
    pos2: np.ndarray, heading2: float, extent2: np.ndarray
) -> bool:
    """
    Check if two oriented bounding boxes overlap.

    Simplified check using circle approximation for speed.
    """
    # Use circle approximation: radius = half diagonal
    r1 = np.sqrt(extent1[0]**2 + extent1[1]**2) / 2
    r2 = np.sqrt(extent2[0]**2 + extent2[1]**2) / 2

    distance = np.linalg.norm(pos1 - pos2)

    return distance < (r1 + r2)


def get_agent_info_from_obs(
    obs: "AgentBatch",
    agent_idx: int
) -> Dict:
    """
    Extract agent information from AgentBatch observation.

    Args:
        obs: AgentBatch observation
        agent_idx: Index of the agent

    Returns:
        Dictionary with agent info
    """
    curr_state = obs.curr_agent_state[agent_idx]

    return {
        'position': curr_state.position.numpy()[:2],
        'velocity': curr_state.velocity.numpy()[:2],
        'heading': curr_state.heading.item(),
        'extent': obs.agent_hist_extent[agent_idx, 0].numpy()[:2] if obs.agent_hist_extent is not None else np.array([4.5, 2.0]),
        'name': obs.agent_name[agent_idx],
    }


def compute_min_ttc(
    obs: "AgentBatch",
    ego_idx: int,
    neighbor_radius: float = 15.0,
    use_extent: bool = False
) -> Tuple[float, Optional[np.ndarray], Optional[int]]:
    """
    Compute minimum TTC between ego and all nearby agents.

    Args:
        obs: AgentBatch observation
        ego_idx: Index of the ego agent
        neighbor_radius: Radius to consider neighbors
        use_extent: Whether to use extent-based TTC

    Returns:
        min_ttc: Minimum TTC found
        collision_point: Estimated collision point
        target_idx: Index of the most dangerous target agent
    """
    ego_info = get_agent_info_from_obs(obs, ego_idx)

    min_ttc = float('inf')
    min_collision_point = None
    min_target_idx = None

    for idx in range(len(obs.agent_name)):
        if idx == ego_idx:
            continue

        target_info = get_agent_info_from_obs(obs, idx)

        # Check distance first
        distance = np.linalg.norm(target_info['position'] - ego_info['position'])
        if distance > neighbor_radius:
            continue

        # Compute TTC
        if use_extent:
            ttc, collision_point = compute_ttc_with_extent(
                ego_info['position'], ego_info['velocity'], ego_info['heading'], ego_info['extent'],
                target_info['position'], target_info['velocity'], target_info['heading'], target_info['extent']
            )
        else:
            ttc, collision_point = compute_ttc_simple(
                ego_info['position'], ego_info['velocity'],
                target_info['position'], target_info['velocity']
            )

        if ttc < min_ttc:
            min_ttc = ttc
            min_collision_point = collision_point
            min_target_idx = idx

    return min_ttc, min_collision_point, min_target_idx