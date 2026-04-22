"""
ASAPRL (Adaptive Safe Autonomous Planning with Reinforcement Learning) Policy.

This module implements the ASAPRL driving policy that combines:
1. A learned prior network (ConvQAC) for generating latent actions
2. Motion skill model for converting actions to trajectories
3. RiskIDM for risk-aware longitudinal control

Reference: Based on implementation from dg_our/tbsim/utils/func_Asaprl.py
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, TYPE_CHECKING

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from trajdata import AgentBatch

from .base import BasePolicy, PolicyState
from .risk_idm import RiskIDMState
from .asaprl_models import get_prior_network, ConvQAC
from .motion_skill_model import motion_skill_model


@dataclass
class ASAPRLState(PolicyState):
    """State for ASAPRL policy."""
    velocity: float = 0.0
    acceleration: float = 0.0
    reference_trajectory: Optional[np.ndarray] = None  # Waypoints in world coordinates
    trajectory_param: float = 0.0  # Current distance along reference trajectory

    # Vehicle dimensions
    width: float = 1.5
    length: float = 4.2

    # Target parameters
    target_speed: float = 15.0  # m/s
    horizon: float = 3.0  # seconds

    # Observation history (5 channels, 200x200)
    obs_channel_0: Optional[np.ndarray] = None  # Navigation map
    obs_channel_1: Optional[np.ndarray] = None  # Ego trajectory history
    obs_channel_2: Optional[np.ndarray] = None  # Current other vehicles
    obs_channel_3: Optional[np.ndarray] = None  # t-1 other vehicles
    obs_channel_4: Optional[np.ndarray] = None  # t-2 other vehicles

    # Position history for trajectory visualization
    ego_positions: Optional[List] = None


class ASAPRLPolicy(BasePolicy):
    """
    ASAPRL driving policy.

    Uses a learned prior network for action generation with RiskIDM safety layer.
    """

    def __init__(
        self,
        dt: float = 0.1,
        target_speed: float = 15.0,
        horizon: float = 3.0,
        ckpt_path: Optional[str] = None,
        neighbor_radius: float = 50.0,
        use_risk_idm: bool = True,
        observation_size: int = 200,
    ):
        """
        Initialize ASAPRL policy.

        Args:
            dt: Time step in seconds
            target_speed: Desired velocity (m/s)
            horizon: Planning horizon (seconds)
            ckpt_path: Path to pretrained prior network checkpoint
            neighbor_radius: Radius to consider neighboring agents (m)
            use_risk_idm: Whether to use RiskIDM safety layer
            observation_size: Size of observation image (pixels)
        """
        super().__init__(dt)
        self.target_speed = target_speed
        self.horizon = horizon
        self.neighbor_radius = neighbor_radius
        self.use_risk_idm = use_risk_idm
        self.observation_size = observation_size

        # Load prior network
        if ckpt_path is None:
            # Default checkpoint path (can be configured)
            ckpt_path = str(Path(__file__).parent.parent / "ckpt" / "asaprl_prior.pth.tar")

        self.prior_network: Optional[ConvQAC] = None
        self.ckpt_path = ckpt_path

        # Initialize observation channels
        self._init_observation_channels()

    def _init_observation_channels(self):
        """Initialize blank observation channels."""
        size = self.observation_size
        self._blank_obs = np.zeros((size, size), dtype=np.uint8)

    def _load_prior_network(self):
        """Load the prior network model."""
        if self.prior_network is None:
            self.prior_network = get_prior_network(self.ckpt_path, action_shape=3)

    def reset(self, obs: "AgentBatch", ego_idx: int) -> ASAPRLState:
        """
        Reset the policy state for a new episode.

        Args:
            obs: AgentBatch observation
            ego_idx: Index of ego agent

        Returns:
            Initial ASAPRLState
        """
        self._load_prior_network()

        # Get ego info
        ego_info = self._get_agent_info(obs, ego_idx)
        velocity = np.linalg.norm(ego_info['velocity'])

        # Get reference trajectory from agent future
        ref_traj = self._get_reference_trajectory(obs, ego_idx, ego_info['position'])

        # Initialize state
        self.state = ASAPRLState(
            agent_name=obs.agent_name[ego_idx],
            dt=self.dt,
            initialized=True,
            velocity=velocity,
            acceleration=0.0,
            reference_trajectory=ref_traj,
            trajectory_param=0.0,
            target_speed=self.target_speed,
            horizon=self.horizon,
        )

        # Initialize observation channels
        size = self.observation_size
        self.state.obs_channel_0 = np.zeros((size, size), dtype=np.uint8)
        self.state.obs_channel_1 = np.zeros((size, size), dtype=np.uint8)
        self.state.obs_channel_2 = np.zeros((size, size), dtype=np.uint8)
        self.state.obs_channel_3 = np.zeros((size, size), dtype=np.uint8)
        self.state.obs_channel_4 = np.zeros((size, size), dtype=np.uint8)

        # Initialize position history
        self.state.ego_positions = [ego_info['position'].tolist()]

        return self.state

    def get_action(self, obs: "AgentBatch", ego_idx: int) -> np.ndarray:
        """
        Compute next action using ASAPRL.

        Args:
            obs: AgentBatch observation
            ego_idx: Index of ego agent

        Returns:
            Next position [x, y, heading]
        """
        if self.state is None or not self.state.initialized:
            self.reset(obs, ego_idx)

        # Get ego info for coordinate transformation
        ego_info = self._get_agent_info(obs, ego_idx)
        ego_pos = ego_info['position']
        ego_heading = ego_info['heading']

        # Generate observation image
        ego_map = self._generate_observation(obs, ego_idx)

        # Get latent action from prior network
        action_mu, latent_action = self._get_action_from_image(ego_map)

        # Scale latent action with moderate ranges
        # Latent action from tanh is in [-1, 1]
        lat1_scaled = latent_action[0] * 5.0  # lateral: [-5, 5] meters
        yaw1_scaled = latent_action[1] * 15.0  # yaw: [-15, 15] degrees
        v1_scaled = (latent_action[2] + 1.0) / 2.0 * self.target_speed  # velocity: [0, target_speed]

        # Convert latent action to trajectory using motion skill model
        traj, _, _, _ = motion_skill_model(
            lat1_scaled,  # lat1: lateral displacement
            yaw1_scaled,  # yaw1: yaw angle change (degrees)
            self.state.velocity,  # current velocity
            self.state.acceleration,  # current acceleration
            v1_scaled,  # v1: target velocity
            int(self.horizon)
        )

        # motion_skill_model generates Frenet coordinates:
        # - traj[:, 0] = lon (longitudinal, forward direction)
        # - traj[:, 1] = lat (lateral, left-right offset)
        # - traj[:, 2] = velocity
        # - traj[:, 3] = yaw in degrees
        # First point is current position, second point is next timestep

        if len(traj) > 1:
            # Get next timestep position in Frenet coordinates
            next_lon = traj[1, 0]
            next_lat = traj[1, 1]
            next_yaw_deg = traj[1, 3]
            next_v = traj[1, 2]

            # Transform Frenet (lon, lat) to world coordinates
            # Frenet coordinates are relative to current heading:
            # - lon: forward direction (along heading)
            # - lat: lateral direction (perpendicular to heading, positive = left)
            cos_h = np.cos(ego_heading)
            sin_h = np.sin(ego_heading)
            next_world_x = ego_pos[0] + next_lon * cos_h - next_lat * sin_h
            next_world_y = ego_pos[1] + next_lon * sin_h + next_lat * cos_h

            # Convert yaw from degrees to radians, add to current heading
            next_heading = ego_heading + next_yaw_deg * np.pi / 180.0
        else:
            # Fallback: stay in place
            next_world_x, next_world_y = ego_pos
            next_heading = ego_heading
            next_v = self.state.velocity

        # Apply RiskIDM safety layer for acceleration adjustment
        if self.use_risk_idm:
            acceleration = self._apply_risk_idm(obs, ego_idx, next_v)
            # Adjust velocity based on RiskIDM
            safe_v = max(0.0, self.state.velocity + acceleration * self.dt)
            # Scale position change by velocity ratio
            if next_v > 0.1:
                velocity_ratio = safe_v / next_v
                next_world_x = ego_pos[0] + (next_world_x - ego_pos[0]) * velocity_ratio
                next_world_y = ego_pos[1] + (next_world_y - ego_pos[1]) * velocity_ratio
            self.state.acceleration = acceleration
            self.state.velocity = safe_v
        else:
            self.state.velocity = next_v
            self.state.acceleration = (next_v - self.state.velocity) / self.dt if self.dt > 0 else 0.0

        return np.array([next_world_x, next_world_y, next_heading])

    def _get_agent_info(self, obs: "AgentBatch", agent_idx: int) -> dict:
        """Extract agent information from AgentBatch.

        IMPORTANT: In agent-centric mode, curr_agent_state is the centered agent's
        world state, NOT each agent's own world state. To get each agent's world
        position/heading, we must use agents_from_world_tf to recover it.
        """
        # Recover each agent's world position and heading from the transform matrix
        # agents_from_world_tf[i] = T_world->agent_i_local
        # Its inverse = T_agent_i_local->world
        # The agent's world position is the translation column of the inverse matrix
        agent_from_world = obs.agents_from_world_tf[agent_idx].cpu().numpy()
        world_from_agent = np.linalg.inv(agent_from_world)
        position = world_from_agent[:2, 2]  # Translation component = world position
        # Heading: rotation angle from the 2x2 rotation sub-matrix
        heading = np.arctan2(world_from_agent[1, 0], world_from_agent[0, 0])

        # Get velocity from agent-centric history
        if obs.agent_hist is not None and obs.agent_hist_len[agent_idx] > 0:
            hist_len = obs.agent_hist_len[agent_idx].item()
            if hist_len >= 2:
                # In agent-centric frame, position at hist[-1] is ~(0,0)
                # Velocity must be computed in world frame
                # Get two most recent world positions via transform
                pos_recent_local = obs.agent_hist[agent_idx, hist_len - 1, :2].numpy()
                pos_prev_local = obs.agent_hist[agent_idx, hist_len - 2, :2].numpy()
                # Transform local velocities to world frame using rotation
                vel_local = (pos_recent_local - pos_prev_local) / self.dt
                rot = world_from_agent[:2, :2]
                velocity = rot @ vel_local
            else:
                velocity = np.zeros(2)
        else:
            velocity = np.zeros(2)

        # Get extent
        extent = obs.agent_hist_extent[agent_idx, -1, :2].numpy() if obs.agent_hist_extent is not None else np.array([4.2, 1.5])

        return {
            'position': position,
            'heading': heading,
            'velocity': velocity,
            'extent': extent,
            'name': obs.agent_name[agent_idx],
        }

    def _get_reference_trajectory(self, obs: "AgentBatch", ego_idx: int, curr_pos: np.ndarray) -> np.ndarray:
        """Get reference trajectory from agent future."""
        if obs.agent_fut is not None and obs.agent_fut_len[ego_idx] > 0:
            fut_len = obs.agent_fut_len[ego_idx].item()
            # Transform future positions to world coordinates
            agent_fut_local = obs.agent_fut[ego_idx, :fut_len, :2].numpy()

            # Get transformation matrix from agents_from_world_tf (not curr_agent_state)
            ego_info = self._get_agent_info(obs, ego_idx)
            heading = ego_info['heading']
            world_from_agent = np.array([
                [np.cos(heading), -np.sin(heading)],
                [np.sin(heading), np.cos(heading)]
            ])

            # Transform to world coordinates
            ref_traj = agent_fut_local @ world_from_agent.T + curr_pos

            # Prepend current position
            ref_traj = np.vstack([curr_pos.reshape(1, 2), ref_traj])
        else:
            # No future, use simple forward projection
            ref_traj = curr_pos.reshape(1, 2)

        return ref_traj

    def _generate_observation(self, obs: "AgentBatch", ego_idx: int) -> np.ndarray:
        """
        Generate 5-channel observation image.

        Channels:
            0: Navigation map (drivable area)
            1: Ego trajectory history
            2: Current other vehicles
            3: t-1 other vehicles
            4: t-2 other vehicles
        """
        size = self.observation_size

        # Get current ego state - use _get_agent_info for correct world coordinates
        ego_info = self._get_agent_info(obs, ego_idx)
        ego_position = ego_info['position']
        ego_heading = ego_info['heading']

        # Update history channels
        if self.state.obs_channel_3 is not None:
            self.state.obs_channel_4 = self.state.obs_channel_3.copy()
        if self.state.obs_channel_2 is not None:
            self.state.obs_channel_3 = self.state.obs_channel_2.copy()

        # Channel 0: Navigation map from rasterized map
        self.state.obs_channel_0 = self._draw_navigation_map(obs, ego_idx)

        # Channel 1: Ego trajectory history
        self.state.ego_positions.append(ego_position.tolist())
        if len(self.state.ego_positions) > 5:
            self.state.ego_positions.pop(0)
        self.state.obs_channel_1 = self._draw_ego_trajectory(ego_position, ego_heading)

        # Channel 2: Current other vehicles
        self.state.obs_channel_2 = self._draw_other_vehicles(obs, ego_idx, ego_position, ego_heading)

        # Combine channels
        result = np.zeros((size, size, 5), dtype=np.uint8)
        result[:, :, 0] = self.state.obs_channel_0
        result[:, :, 1] = self.state.obs_channel_1
        result[:, :, 2] = self.state.obs_channel_2
        result[:, :, 3] = self.state.obs_channel_3 if self.state.obs_channel_3 is not None else self._blank_obs
        result[:, :, 4] = self.state.obs_channel_4 if self.state.obs_channel_4 is not None else self._blank_obs

        return result.transpose(2, 0, 1)  # [C, H, W]

    def _draw_navigation_map(self, obs: "AgentBatch", ego_idx: int) -> np.ndarray:
        """
        Draw navigation map from rasterized map data.

        For trajdata rasterized maps:
        - Channel 0: drivable_area (RoadArea and ROAD_LANE areas)
        - Channel 1: lane_divider (lane lines)
        - Channel 2: ped_area (pedestrian areas)

        This matches the ASAPRL expected format after processing.
        """
        size = self.observation_size

        # Check if maps are available
        if obs.maps is not None and len(obs.maps) > ego_idx:
            try:
                ego_maps = obs.maps[ego_idx]  # [num_layers, H, W]

                # Convert to numpy
                if hasattr(ego_maps, 'numpy'):
                    ego_maps = ego_maps.numpy()

                # For trajdata maps: use channel 0 (drivable_area) + channel 1 (lane_divider)
                # Merge drivable area and lane dividers to create navigation map
                if ego_maps.shape[0] >= 2:
                    # Use drivable_area (channel 0) and lane_divider (channel 1)
                    selected_channels = ego_maps[[0, 1]]
                    merged_map = selected_channels.max(axis=0)
                elif ego_maps.shape[0] >= 1:
                    # Only drivable_area available
                    merged_map = ego_maps[0]
                else:
                    return np.zeros((size, size), dtype=np.uint8)

                # Process to match ASAPRL expected format:
                # Original raster is at 12 px/m, 224x224
                # Target is 3 px/m, 200x200

                # Step 1: Rotate 90 degrees clockwise (matching original ASAPRL code)
                rotated_map = np.rot90(merged_map, k=-1)

                # Step 2: Downsample by factor of 4 (12 px/m -> 3 px/m)
                # The raster map is 224x224 at 12 px/m (covers ~18.7m)
                # We want 56x56 at 3 px/m (covers ~18.7m), then pad to 200x200 (covers ~67m)
                original_size = merged_map.shape[0]  # Should be 224
                scale_factor = 4
                new_size = original_size // scale_factor  # 56

                downsampled = cv2.resize(rotated_map, (new_size, new_size))

                # Step 3: Center pad to 200x200
                pad_total = size - new_size  # 144
                pad_top = pad_total // 2
                pad_bottom = pad_total - pad_top

                result = np.pad(downsampled,
                               ((pad_top, pad_bottom), (pad_top, pad_bottom)),
                               mode='constant', constant_values=0)

                # Normalize to 0-255 range if needed
                if result.max() <= 1.0:
                    result = (result * 255).astype(np.uint8)
                else:
                    result = result.astype(np.uint8)

                return result

            except Exception as e:
                # Fall back to blank map on error
                pass

        # Return blank map if no map data available
        return np.zeros((size, size), dtype=np.uint8)

    def _draw_ego_trajectory(self, curr_pos: np.ndarray, heading: float) -> np.ndarray:
        """Draw ego trajectory history on observation image."""
        size = self.observation_size
        img = np.zeros((size, size), dtype=np.uint8)

        center = size // 2

        if self.state.ego_positions and len(self.state.ego_positions) > 1:
            # Draw trajectory relative to current position
            positions = np.array(self.state.ego_positions)

            # Transform positions to ego-centric coordinates
            rot_matrix = np.array([
                [np.cos(-heading), -np.sin(-heading)],
                [np.sin(-heading), np.cos(-heading)]
            ])

            relative_pos = (positions - curr_pos) @ rot_matrix.T

            # Scale to image coordinates (assume 3 pixels per meter)
            scale = 3
            pixel_pos = (relative_pos * scale + center).astype(int)

            # Draw trajectory
            for pos in pixel_pos:
                x, y = pos[0], size - 1 - pos[1]  # Flip y for image coordinates
                if 0 <= x < size and 0 <= y < size:
                    cv2.circle(img, (x, y), 1, 255, -1)

        # Draw current position at center
        cv2.circle(img, (center, center), 2, 255, -1)

        return img

    def _draw_other_vehicles(self, obs: "AgentBatch", ego_idx: int, ego_pos: np.ndarray, ego_heading: float) -> np.ndarray:
        """Draw other vehicles on observation image."""
        size = self.observation_size
        img = np.zeros((size, size), dtype=np.uint8)

        center = size // 2

        rot_matrix = np.array([
            [np.cos(-ego_heading), -np.sin(-ego_heading)],
            [np.sin(-ego_heading), np.cos(-ego_heading)]
        ])

        scale = 3  # pixels per meter

        for idx in range(len(obs.agent_name)):
            if idx == ego_idx:
                continue

            other_info = self._get_agent_info(obs, idx)
            other_pos = other_info['position']

            # Check distance
            distance = np.linalg.norm(other_pos - ego_pos)
            if distance > self.neighbor_radius:
                continue

            # Transform to ego-centric coordinates
            relative_pos = (other_pos - ego_pos) @ rot_matrix.T
            other_heading = other_info['heading'] - ego_heading

            # Convert to pixel coordinates
            pixel_x = int(relative_pos[0] * scale + center)
            pixel_y = int(size - 1 - relative_pos[1] * scale - center + center)

            # Draw vehicle as rectangle
            extent = other_info['extent']
            w = int(extent[1] * scale)
            l = int(extent[0] * scale)

            # Calculate four corners
            corners = self._get_vehicle_corners(pixel_x, pixel_y, other_heading, w, l)

            # Fill polygon
            cv2.fillPoly(img, [corners], 255)

        return img

    def _get_vehicle_corners(self, cx: int, cy: int, heading: float, width: int, length: int) -> np.ndarray:
        """Get vehicle rectangle corners for drawing."""
        heading_vec = np.array([np.cos(heading), np.sin(heading)])
        perp_vec = np.array([-heading_vec[1], heading_vec[0]])

        front_left = np.array([cx, cy]) + length // 2 * heading_vec + width // 2 * perp_vec
        front_right = np.array([cx, cy]) + length // 2 * heading_vec - width // 2 * perp_vec
        rear_left = np.array([cx, cy]) - length // 2 * heading_vec + width // 2 * perp_vec
        rear_right = np.array([cx, cy]) - length // 2 * heading_vec - width // 2 * perp_vec

        return np.array([front_left, front_right, rear_right, rear_left], dtype=np.int32)

    def _get_action_from_image(self, image: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Get latent action from prior network.

        Args:
            image: Observation image [C, H, W]

        Returns:
            action_mu: Raw action output
            latent_action: Tanh-processed action [lat1, yaw1, v1]
        """
        image_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            action = self.prior_network.forward(image_tensor)
            action_mu = action['logit'][0]  # shape: [batch, action_shape]
            latent_action = torch.tanh(action_mu).cpu().detach().numpy()
            # latent_action shape: [batch, action_shape], take first batch
            if latent_action.ndim == 2:
                latent_action = latent_action[0]  # [action_shape]

        return action_mu, latent_action

    def _apply_risk_idm(self, obs: "AgentBatch", ego_idx: int, planned_v: float) -> float:
        """Apply RiskIDM safety layer for acceleration adjustment."""
        from .risk_idm import risk_idm_formula

        # Compute TTC with surrounding agents
        ttc, collision_point, target_idx = self._compute_min_ttc(obs, ego_idx)

        if collision_point is not None:
            ego_info = self._get_agent_info(obs, ego_idx)
            se = np.linalg.norm(collision_point - ego_info['position'])

            if target_idx is not None:
                target_info = self._get_agent_info(obs, target_idx)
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
            v_0=self.target_speed,
            a_max=5.0,
            a_min=-5.0,
            sp=sp,
            vp=vp
        )

        return acceleration

    def _compute_min_ttc(self, obs: "AgentBatch", ego_idx: int) -> Tuple[float, Optional[np.ndarray], Optional[int]]:
        """Compute minimum TTC with surrounding agents."""
        from .ttc_utils import compute_min_ttc
        return compute_min_ttc(obs, ego_idx, self.neighbor_radius, use_extent=True)

    def _advance_on_trajectory(self, distance: float) -> np.ndarray:
        """Advance along reference trajectory by given distance."""
        if self.state.reference_trajectory is None or len(self.state.reference_trajectory) < 2:
            return self.state.reference_trajectory[0] if self.state.reference_trajectory is not None else np.zeros(2)

        ref_traj = self.state.reference_trajectory
        current_param = self.state.trajectory_param

        # Compute cumulative distances
        cum_dist = [0.0]
        for i in range(1, len(ref_traj)):
            d = np.linalg.norm(ref_traj[i] - ref_traj[i - 1])
            cum_dist.append(cum_dist[-1] + d)

        # Find new parameter
        new_param = min(current_param + distance, cum_dist[-1])
        self.state.trajectory_param = new_param

        # Interpolate position
        for i in range(len(cum_dist) - 1):
            if cum_dist[i] <= new_param <= cum_dist[i + 1]:
                alpha = (new_param - cum_dist[i]) / (cum_dist[i + 1] - cum_dist[i] + 1e-6)
                return (1 - alpha) * ref_traj[i] + alpha * ref_traj[i + 1]

        return ref_traj[-1]

    def _get_heading_from_trajectory(self) -> float:
        """Get heading from reference trajectory direction."""
        if self.state.reference_trajectory is None or len(self.state.reference_trajectory) < 2:
            return 0.0

        ref_traj = self.state.reference_trajectory
        current_param = self.state.trajectory_param

        # Compute cumulative distances
        cum_dist = [0.0]
        for i in range(1, len(ref_traj)):
            d = np.linalg.norm(ref_traj[i] - ref_traj[i - 1])
            cum_dist.append(cum_dist[-1] + d)

        for i in range(len(cum_dist) - 1):
            if cum_dist[i] <= current_param <= cum_dist[i + 1]:
                direction = ref_traj[i + 1] - ref_traj[i]
                if np.linalg.norm(direction) > 1e-6:
                    return np.arctan2(direction[1], direction[0])

        return 0.0

    def update_state(self, **kwargs):
        """Update policy state parameters."""
        for key, value in kwargs.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)