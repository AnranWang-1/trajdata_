"""
RiskIDM (Risk-aware Intelligent Driver Model) Policy.

This module implements the RiskIDM model for longitudinal vehicle control,
which extends the classic IDM with risk-awareness based on TTC.

Reference: Based on implementation from dg_our/tbsim/utils/SubModel.py
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from trajdata import AgentBatch

from .base import BasePolicy, PolicyState
from .ttc_utils import compute_min_ttc, get_agent_info_from_obs


@dataclass
class RiskIDMState(PolicyState):
    """State for RiskIDM policy."""
    velocity: float = 0.0
    reference_trajectory: Optional[np.ndarray] = None
    trajectory_param: float = 0.0  # Parameter along reference trajectory

    # IDM parameters
    desired_velocity: float = 15.0  # v_0
    max_acceleration: float = 5.0   # a_max
    min_acceleration: float = -5.0  # a_min
    delta: float = 4.0              # Acceleration exponent
    time_headway: float = 0.5       # T
    delta_t0: float = 2.0           # delta_t0
    comfortable_decel: float = 2.0  # a_comf


def risk_idm_formula(
    ve: float,
    se: float,
    r: float,
    v_0: float = 15.0,
    a_max: float = 5.0,
    delta: float = 4.0,
    delta_t0: float = 2.0,
    T: float = 0.5,
    a_comf: float = 2.0,
    sp: Optional[float] = None,
    vp: Optional[float] = None,
    a_min: float = -5.0
) -> float:
    """
    RiskIDM acceleration formula.

    Based on TTC (Time-To-Collision) risk metric.

    Args:
        ve: Ego vehicle velocity
        se: Distance from ego to collision point
        r: TTC (risk value)
        v_0: Desired velocity
        a_max: Maximum acceleration
        delta: Acceleration exponent
        delta_t0: Time threshold
        T: Time headway
        a_comf: Comfortable deceleration
        sp: Distance from target to collision point
        vp: Target vehicle velocity
        a_min: Minimum acceleration (max deceleration)

    Returns:
        Acceleration (m/s^2)
    """
    # Prevent division by zero
    if v_0 == 0:
        v_0 = 1e-6
    if r == 0:
        r = 1e-6

    v1, v2 = ve, ve

    # Compute velocity range based on collision geometry
    if sp is not None and vp is not None and sp != np.nan and sp != np.inf and vp > 0:
        v1 = se * vp / (vp * (delta_t0 + T) + sp)
        v2 = se * vp / (sp - vp * (delta_t0 + T))

    delta_ve = ve - (v1 + v2) / 2.0

    if v2 < 0:
        v2 = v1
        delta_ve = v1 - ve
        f_ve = max((v2 - v1) / 2 - np.abs(delta_ve), 0)
        r_star = delta_t0 + f_ve / np.sqrt(a_max * a_comf)
        d_s = a_max * (1 - np.power(ve / v_0, delta) - np.power(r_star / r, 2))
        return max(d_s, a_min)

    # Compute risk factor
    f_ve = max((v2 - v1) / 2 - np.abs(delta_ve), 0)
    r_star = delta_t0 + f_ve / np.sqrt(a_max * a_comf)

    # Compute acceleration
    d_s = a_max * min(1.0, (1 - np.power(ve / v_0, delta) - np.power(r_star / r, 2) * np.sign(-delta_ve)))

    return max(d_s, a_min)


class RiskIDMPolicy(BasePolicy):
    """
    RiskIDM driving policy.

    Uses TTC-based risk assessment for longitudinal control.
    """

    def __init__(
        self,
        dt: float = 0.1,
        desired_velocity: float = 15.0,
        max_acceleration: float = 5.0,
        min_acceleration: float = -5.0,
        neighbor_radius: float = 50.0
    ):
        """
        Initialize RiskIDM policy.

        Args:
            dt: Time step
            desired_velocity: Target velocity (m/s)
            max_acceleration: Maximum acceleration (m/s^2)
            min_acceleration: Minimum acceleration (m/s^2)
            neighbor_radius: Radius to consider neighbors (m)
        """
        super().__init__(dt)
        self.desired_velocity = desired_velocity
        self.max_acceleration = max_acceleration
        self.min_acceleration = min_acceleration
        self.neighbor_radius = neighbor_radius

    def reset(self, obs: "AgentBatch", ego_idx: int) -> RiskIDMState:
        """
        Reset the policy state.

        Args:
            obs: AgentBatch observation
            ego_idx: Index of ego agent

        Returns:
            Initial RiskIDMState
        """
        ego_info = get_agent_info_from_obs(obs, ego_idx)
        velocity = np.linalg.norm(ego_info['velocity'])

        # Get reference trajectory from agent future
        if obs.agent_fut is not None and obs.agent_fut_len[ego_idx] > 0:
            fut_len = obs.agent_fut_len[ego_idx].item()
            ref_traj = obs.agent_fut[ego_idx, :fut_len, :2].numpy()
            # Prepend current position
            curr_pos = ego_info['position']
            ref_traj = np.vstack([curr_pos.reshape(1, 2), ref_traj])
        else:
            ref_traj = ego_info['position'].reshape(1, 2)

        self.state = RiskIDMState(
            agent_name=obs.agent_name[ego_idx],
            dt=self.dt,
            initialized=True,
            velocity=velocity,
            reference_trajectory=ref_traj,
            trajectory_param=0.0,
            desired_velocity=self.desired_velocity,
            max_acceleration=self.max_acceleration,
            min_acceleration=self.min_acceleration
        )

        return self.state

    def get_action(self, obs: "AgentBatch", ego_idx: int) -> np.ndarray:
        """
        Compute next action using RiskIDM.

        Args:
            obs: AgentBatch observation
            ego_idx: Index of ego agent

        Returns:
            Next position [x, y, heading]
        """
        if self.state is None:
            self.reset(obs, ego_idx)

        # Get ego info
        ego_info = get_agent_info_from_obs(obs, ego_idx)

        # Compute TTC with all neighbors
        ttc, collision_point, target_idx = compute_min_ttc(
            obs, ego_idx, self.neighbor_radius, use_extent=False
        )

        # Compute distance to collision point
        if collision_point is not None:
            se = np.linalg.norm(collision_point - ego_info['position'])
            # Get target info for sp, vp
            if target_idx is not None:
                target_info = get_agent_info_from_obs(obs, target_idx)
                sp = np.linalg.norm(collision_point - target_info['position'])
                vp = np.linalg.norm(target_info['velocity'])
            else:
                sp = None
                vp = None
        else:
            se = float('inf')
            sp = None
            vp = None

        # Compute RiskIDM acceleration
        acceleration = risk_idm_formula(
            ve=self.state.velocity,
            se=se,
            r=ttc,
            v_0=self.state.desired_velocity,
            a_max=self.state.max_acceleration,
            a_min=self.state.min_acceleration,
            sp=sp,
            vp=vp
        )

        # Update velocity
        new_velocity = max(0.0, self.state.velocity + acceleration * self.dt)
        self.state.velocity = new_velocity

        # Compute new position along reference trajectory
        if self.state.reference_trajectory is not None and len(self.state.reference_trajectory) > 1:
            # Move along trajectory
            move_distance = new_velocity * self.dt
            new_pos = self._advance_on_trajectory(move_distance)
        else:
            # No reference trajectory, move in current heading direction
            heading = ego_info['heading']
            new_pos = ego_info['position'] + new_velocity * self.dt * np.array([np.cos(heading), np.sin(heading)])

        # Compute heading from trajectory or current heading
        heading = self._get_heading_from_trajectory()

        # Update state
        self.state.initialized = True

        return np.array([new_pos[0], new_pos[1], heading])

    def _advance_on_trajectory(self, distance: float) -> np.ndarray:
        """
        Advance along reference trajectory by given distance.

        Args:
            distance: Distance to advance (m)

        Returns:
            New position [x, y]
        """
        if self.state.reference_trajectory is None or len(self.state.reference_trajectory) < 2:
            return self.state.reference_trajectory[0] if self.state.reference_trajectory is not None else np.zeros(2)

        ref_traj = self.state.reference_trajectory
        current_param = self.state.trajectory_param

        # Compute cumulative distances
        cum_dist = [0.0]
        for i in range(1, len(ref_traj)):
            d = np.linalg.norm(ref_traj[i] - ref_traj[i-1])
            cum_dist.append(cum_dist[-1] + d)

        # Find new parameter
        new_param = min(current_param + distance, cum_dist[-1])
        self.state.trajectory_param = new_param

        # Interpolate position
        for i in range(len(cum_dist) - 1):
            if cum_dist[i] <= new_param <= cum_dist[i+1]:
                alpha = (new_param - cum_dist[i]) / (cum_dist[i+1] - cum_dist[i] + 1e-6)
                return (1 - alpha) * ref_traj[i] + alpha * ref_traj[i+1]

        return ref_traj[-1]

    def _get_heading_from_trajectory(self) -> float:
        """Get heading from reference trajectory direction."""
        if self.state.reference_trajectory is None or len(self.state.reference_trajectory) < 2:
            return 0.0

        ref_traj = self.state.reference_trajectory
        current_param = self.state.trajectory_param

        # Find segment
        cum_dist = [0.0]
        for i in range(1, len(ref_traj)):
            d = np.linalg.norm(ref_traj[i] - ref_traj[i-1])
            cum_dist.append(cum_dist[-1] + d)

        for i in range(len(cum_dist) - 1):
            if cum_dist[i] <= current_param <= cum_dist[i+1]:
                direction = ref_traj[i+1] - ref_traj[i]
                if np.linalg.norm(direction) > 1e-6:
                    return np.arctan2(direction[1], direction[0])

        return 0.0

    def update_state(self, **kwargs):
        """Update policy state parameters."""
        for key, value in kwargs.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)