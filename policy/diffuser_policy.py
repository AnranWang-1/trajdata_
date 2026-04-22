"""
Diffuser Policy for agent trajectory prediction using TRACE diffusion model.

This policy uses DiffuserModel for trajectory generation of other agents.
Adapted from traffic-behavior-simulation for trajdata compatibility.

Based on dg_our project's TRACE diffusion model.
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from trajdata import AgentBatch

from .base import BasePolicy, PolicyState


@dataclass
class DiffuserState(PolicyState):
    """State for Diffuser policy."""
    pass


@dataclass
class DiffuserAction:
    """Action output from Diffuser policy."""
    positions: torch.Tensor  # [num_agents, horizon, 2]
    yaws: torch.Tensor  # [num_agents, horizon, 1]


def to_cpu_numpy(tensor):
    """Convert tensor to numpy array on CPU."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor


class DiffuserPolicy(BasePolicy):
    """
    Diffuser Policy for agent trajectory prediction.

    Uses TRACE diffusion model for trajectory generation.
    Designed for non-ego agents in MultiPolicyManager.
    """

    def __init__(
        self,
        device,
        ckpt_path: Optional[str] = None,
        num_samp: int = 1,
        horizon: int = 52,
        step_time: float = 0.1,
        n_timesteps: int = 100,
        output_horizon: int = 52,
        dt: float = 0.1,
    ):
        """
        Initialize DiffuserPolicy.

        Args:
            device: torch device
            ckpt_path: path to checkpoint file
            num_samp: number of samples per agent
            horizon: diffusion model horizon (default 52)
            step_time: time per step
            n_timesteps: diffusion steps (default 100 for speed)
            output_horizon: number of steps to output
            dt: time step for BasePolicy
        """
        super().__init__(dt)
        self.device = device
        self.num_samp = num_samp
        self.horizon = horizon
        self.step_time = step_time
        self.n_timesteps = n_timesteps
        self.output_horizon = output_horizon

        # Default checkpoint path
        if ckpt_path is None:
            ckpt_path = "checkpoints/diffuser.ckpt"

        # Load DiffuserModel
        self.diffuser_model = self._load_diffuser_model(ckpt_path)
        self.diffuser_model.to(device)
        self.diffuser_model.eval()

    def _load_diffuser_model(self, ckpt_path: str):
        """Load DiffuserModel from checkpoint."""
        import os

        # Try to import DiffuserModel
        try:
            from tbsim.models.trace import DiffuserModel
        except ImportError:
            # Try from local models
            try:
                from .diffuser_models import DiffuserModel
            except ImportError:
                raise ImportError(
                    "DiffuserModel not found. Please ensure tbsim.models.trace "
                    "is available or provide a local diffuser_models.py"
                )

        # Model config (matching dg_our pretrained checkpoint settings)
        model_config = {
            'map_encoder_model_arch': 'resnet18',
            'input_image_shape': (4, 224, 224),
            'map_feature_dim': 256,
            'map_grid_feature_dim': 32,
            'diffuser_model_arch': 'TemporalMapUnet',
            'horizon': 52,
            'observation_dim': 4,
            'action_dim': 2,
            'output_dim': 2,
            'cond_feature_dim': 256,
            'rasterized_map': True,
            'use_map_feat_global': False,
            'use_map_feat_grid': True,
            'hist_num_frames': 31,
            'hist_feature_dim': 128,
            'n_timesteps': self.n_timesteps,
            'loss_type': 'l2',
            'action_weight': 1.0,
            'loss_discount': 1.0,
            'dim_mults': (2, 4, 8),
            'dynamics_type': {
                'Bicycle': {
                    'max_steer': 0.5,
                    'max_yawvel': 3,
                    'acce_bound': [-10, 8],
                    'vbound': [0, 20],
                    'wheelbase': 2.0,
                    'd_f': 1.0,
                    'd_r': 1.0
                },
                'Unicycle': {'max_steer': 0.3, 'max_yawvel': 0.5, 'acce_bound': [-5, 5]}
            },
            'dynamics_kwargs': {},
            'base_dim': 32,
            'diffuser_input_mode': 'state_and_action',
            'use_conditioning': True,
            'cond_fill_value': -1.0,
            'diffuser_norm_info': (
                [-3.538049, 0.004175, -1.360894, 0.001894, 0.015233, 0.000562],
                [2.304491, 0.462847, 0.426683, 0.19193, 0.255089, 0.175583]
            ),
            'agent_hist_norm_info': ([0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]),
            'neighbor_hist_norm_info': ([0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]),
            'dt': 0.1,
        }

        model = DiffuserModel(**model_config)

        if os.path.exists(ckpt_path):
            print(f"Loading DiffuserModel checkpoint from {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location='cpu')

            # Load state dict - handle 'nets.policy.' prefix
            if 'state_dict' in checkpoint:
                ckpt_state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                ckpt_state_dict = checkpoint['model']
            else:
                ckpt_state_dict = checkpoint

            # Remove 'nets.policy.' prefix from checkpoint keys
            new_state_dict = {}
            for k, v in ckpt_state_dict.items():
                if k.startswith('nets.policy.'):
                    new_key = k[len('nets.policy.'):]
                    new_state_dict[new_key] = v
                else:
                    new_state_dict[k] = v

            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)

            if missing_keys:
                print(f"Warning: Missing keys in checkpoint: {missing_keys[:5]}...")
            if unexpected_keys:
                print(f"Warning: Unexpected keys in checkpoint: {unexpected_keys[:5]}...")

            print(f"Successfully loaded DiffuserModel from {ckpt_path}")
        else:
            print(f"Warning: Checkpoint not found at {ckpt_path}, using random weights")

        return model

    def eval(self):
        """Set policy to evaluation mode."""
        self.diffuser_model.eval()

    def reset(self, obs: "AgentBatch" = None, ego_idx: int = 0) -> DiffuserState:
        """Reset policy state."""
        self.state = DiffuserState(agent_name="", dt=self.dt, initialized=True)
        return self.state

    def _to_torch(self, data):
        """Convert numpy array to torch tensor if needed."""
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data)
        return data

    def _build_batch_from_agent_batch(
        self,
        obs: "AgentBatch",
        agent_indices: Optional[List[int]] = None,
    ) -> Dict:
        """
        Build a data batch for DiffuserModel from AgentBatch.

        Args:
            obs: AgentBatch observation
            agent_indices: optional indices to select specific agents

        Returns:
            batch dict compatible with DiffuserModel
        """
        device = self.device
        num_agents = len(obs.agent_name)

        if agent_indices is None:
            agent_indices = list(range(num_agents))

        num_selected = len(agent_indices)
        if num_selected == 0:
            return None

        batch = {}

        # History data
        hist_num_frames = 31  # Default for diffuser model

        if obs.agent_hist is not None:
            max_hist_len = obs.agent_hist.shape[1]
            hist_positions = np.zeros((num_selected, max_hist_len, 2))
            hist_yaws = np.zeros((num_selected, max_hist_len, 1))
            hist_avail = np.zeros((num_selected, max_hist_len), dtype=bool)

            for i, idx in enumerate(agent_indices):
                hist_len = obs.agent_hist_len[idx].item()
                if hist_len > 0:
                    # agent_hist format: [x, y, xd, yd, heading]
                    hist_positions[i, :hist_len] = obs.agent_hist[idx, :hist_len, :2].numpy()
                    hist_yaws[i, :hist_len, 0] = obs.agent_hist[idx, :hist_len, 4].numpy()  # heading
                    hist_avail[i, :hist_len] = True
        else:
            hist_positions = np.zeros((num_selected, hist_num_frames, 2))
            hist_yaws = np.zeros((num_selected, hist_num_frames, 1))
            hist_avail = np.zeros((num_selected, hist_num_frames), dtype=bool)

        # Pad or truncate history
        current_hist_len = hist_positions.shape[1]
        if current_hist_len < hist_num_frames:
            pad_len = hist_num_frames - current_hist_len
            hist_positions = np.concatenate([
                np.repeat(hist_positions[:, :1], pad_len, axis=1),
                hist_positions
            ], axis=1)
            hist_yaws = np.concatenate([
                np.repeat(hist_yaws[:, :1], pad_len, axis=1),
                hist_yaws
            ], axis=1)
            hist_avail = np.concatenate([
                np.zeros((num_selected, pad_len), dtype=bool),
                hist_avail
            ], axis=1)
        elif current_hist_len > hist_num_frames:
            hist_positions = hist_positions[:, -hist_num_frames:]
            hist_yaws = hist_yaws[:, -hist_num_frames:]
            hist_avail = hist_avail[:, -hist_num_frames:]

        batch['history_positions'] = torch.tensor(hist_positions, dtype=torch.float32, device=device)
        batch['history_yaws'] = torch.tensor(hist_yaws, dtype=torch.float32, device=device)
        batch['history_availabilities'] = torch.tensor(hist_avail, dtype=torch.bool, device=device)

        # Compute history speeds from positions
        if hist_positions.shape[1] > 1:
            hist_diff = hist_positions[:, 1:] - hist_positions[:, :-1]
            hist_dist = np.linalg.norm(hist_diff, axis=-1)
            first_speed = hist_dist[:, 0:1]
            hist_speeds = np.concatenate([first_speed, hist_dist], axis=1)
        else:
            hist_speeds = np.zeros((num_selected, hist_num_frames))
        batch['history_speeds'] = torch.tensor(hist_speeds, dtype=torch.float32, device=device)

        # Extent and type
        if obs.agent_hist_extent is not None:
            extents = np.zeros((num_selected, 2))
            for i, idx in enumerate(agent_indices):
                extents[i] = obs.agent_hist_extent[idx, -1, :2].numpy()
        else:
            extents = np.ones((num_selected, 2)) * 4.0
        batch['extent'] = torch.tensor(extents, dtype=torch.float32, device=device)
        batch['type'] = torch.ones(num_selected, device=device)

        # Current speed
        curr_speeds = np.zeros(num_selected)
        for i, idx in enumerate(agent_indices):
            curr_state = obs.curr_agent_state[idx]
            curr_speeds[i] = np.linalg.norm(curr_state.velocity.numpy())
        batch['curr_speed'] = torch.tensor(curr_speeds, dtype=torch.float32, device=device)

        # Map data
        map_channels = 4
        if obs.maps is not None:
            maps = np.zeros((num_selected, map_channels, 224, 224))
            for i, idx in enumerate(agent_indices):
                if idx < len(obs.maps):
                    map_data = obs.maps[idx].numpy()
                    if map_data.shape[0] > map_channels:
                        map_data = map_data[:map_channels]
                    elif map_data.shape[0] < map_channels:
                        pad = np.zeros((map_channels - map_data.shape[0], 224, 224))
                        map_data = np.concatenate([map_data, pad], axis=0)
                    maps[i] = map_data
            batch['image'] = torch.tensor(maps, dtype=torch.float32, device=device)
        else:
            batch['image'] = torch.zeros(num_selected, map_channels, 224, 224, device=device)

        # Transformation matrices
        world_from_agent = np.zeros((num_selected, 3, 3))
        for i, idx in enumerate(agent_indices):
            curr_state = obs.curr_agent_state[idx]
            pos = curr_state.position.numpy()
            yaw = curr_state.heading.item()
            cos_h, sin_h = np.cos(yaw), np.sin(yaw)
            world_from_agent[i] = [
                [cos_h, -sin_h, pos[0]],
                [sin_h, cos_h, pos[1]],
                [0, 0, 1]
            ]
        batch['world_from_agent'] = torch.tensor(world_from_agent, dtype=torch.float32, device=device)
        batch['agent_from_world'] = torch.linalg.inv(batch['world_from_agent'])
        batch['raster_from_agent'] = batch['world_from_agent']  # Simplified

        # Neighbor data (empty)
        batch['all_other_agents_history_positions'] = torch.zeros(num_selected, 0, hist_num_frames, 2, device=device)
        batch['all_other_agents_history_yaws'] = torch.zeros(num_selected, 0, hist_num_frames, 1, device=device)
        batch['all_other_agents_history_speeds'] = torch.zeros(num_selected, 0, hist_num_frames, device=device)
        batch['all_other_agents_history_availabilities'] = torch.zeros(num_selected, 0, hist_num_frames, device=device, dtype=torch.bool)
        batch['all_other_agents_extents'] = torch.zeros(num_selected, 0, 2, device=device)
        batch['neigh_types'] = torch.zeros(num_selected, 0, device=device)

        # Scene index
        batch['scene_index'] = torch.zeros(num_selected, device=device, dtype=torch.long)

        return batch

    def get_action(
        self,
        obs: "AgentBatch",
        ego_idx: int = 0,
        agent_indices: Optional[List[int]] = None,
        **kwargs
    ) -> Tuple[DiffuserAction, Dict]:
        """
        Get action for agents using diffusion model.

        Args:
            obs: AgentBatch observation
            ego_idx: Index of ego agent (not used in batch prediction)
            agent_indices: Specific agent indices to predict. If None, predict all non-ego.

        Returns:
            DiffuserAction with positions and yaws
        """
        device = self.device
        num_agents = len(obs.agent_name)

        # Default: predict for all non-ego agents
        if agent_indices is None:
            agent_indices = [i for i in range(num_agents) if i != ego_idx]

        if len(agent_indices) == 0:
            return DiffuserAction(
                positions=torch.zeros(0, self.horizon, 2, device=device),
                yaws=torch.zeros(0, self.horizon, 1, device=device)
            ), {}

        # Build batch for diffusion model
        batch = self._build_batch_from_agent_batch(obs, agent_indices)
        if batch is None:
            return DiffuserAction(
                positions=torch.zeros(0, self.horizon, 2, device=device),
                yaws=torch.zeros(0, self.horizon, 1, device=device)
            ), {}

        # Run diffusion model
        with torch.no_grad():
            pred = self.diffuser_model(
                batch,
                num_samp=self.num_samp,
                return_diffusion=False,
                return_guidance_losses=False,
                apply_guidance=False
            )

        # Extract predictions
        pred_positions = pred['predictions']['positions']  # [num_agents, num_samp, horizon, 2]
        pred_yaws = pred['predictions']['yaws']  # [num_agents, num_samp, horizon, 1]

        pred_positions_final = pred_positions[:, 0, :self.output_horizon]
        pred_yaws_final = pred_yaws[:, 0, :self.output_horizon]

        action = DiffuserAction(
            positions=pred_positions_final,
            yaws=pred_yaws_final,
        )

        return action, {'agent_indices': agent_indices}

    def get_action_for_agent_batch(
        self,
        obs: "AgentBatch",
        agent_indices: List[int],
    ) -> Dict[int, np.ndarray]:
        """
        Get actions for specific agents as world-coordinate positions.

        Args:
            obs: AgentBatch observation
            agent_indices: Indices of agents to predict

        Returns:
            Dict mapping agent indices to [x, y, heading] arrays for first timestep
        """
        action, _ = self.get_action(obs, agent_indices=agent_indices)

        positions = action.positions.cpu().numpy()  # [num_agents, horizon, 2]
        yaws = action.yaws.cpu().numpy()  # [num_agents, horizon, 1]

        actions_dict = {}
        for i, idx in enumerate(agent_indices):
            # Get first timestep prediction in agent-local frame
            pred_pos = positions[i, 0]  # [2]
            pred_yaw = yaws[i, 0, 0]  # scalar

            # Transform from agent-local to world coordinates
            curr_state = obs.curr_agent_state[idx]
            curr_pos = curr_state.position.numpy()
            curr_yaw = curr_state.heading.item()

            cos_h = np.cos(curr_yaw)
            sin_h = np.sin(curr_yaw)
            world_x = curr_pos[0] + pred_pos[0] * cos_h - pred_pos[1] * sin_h
            world_y = curr_pos[1] + pred_pos[0] * sin_h + pred_pos[1] * cos_h
            world_heading = curr_yaw + pred_yaw

            actions_dict[idx] = np.array([world_x, world_y, world_heading])

        return actions_dict
