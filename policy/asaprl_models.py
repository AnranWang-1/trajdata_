"""
ASAPRL Model Components.

This module contains neural network models for ASAPRL policy,
ported from dg_our/tbsim/models/policy/.

Dependencies:
    - torch
    - ding (DI-engine RL framework) - for ContinuousQAC base class
"""

from typing import Union, Sequence, Optional, Tuple
import torch
import torch.nn as nn

try:
    from ding.model.template import ContinuousQAC
    from ding.model.common import RegressionHead, ReparameterizationHead, FCEncoder
    from ding.torch_utils import ResBlock, Flatten
    HAS_DING = True
except ImportError:
    HAS_DING = False
    ContinuousQAC = object


class ConvEncoderASAPRL(nn.Module):
    """
    Convolutional encoder matching ASAPRL checkpoint structure.

    Structure from checkpoint:
    - main.0: Conv2d(5, 128, 3, 2)
    - main.1: Conv2d(128, 128, 3, 2)
    - main.2: Conv2d(128, 64, 3, 2)
    - mid: Linear(flatten_size, 64)

    Note: No activation in main Sequential (passed separately)
    """

    def __init__(
            self,
            obs_shape: Tuple,
            hidden_size_list: Tuple = (128, 128, 64),
            kernel_size: Tuple = (3, 3, 3),
            stride: Tuple = (2, 2, 2),
            activation: Optional[nn.Module] = None,
            norm_type: Optional[str] = None
    ) -> None:
        super(ConvEncoderASAPRL, self).__init__()
        self._obs_shape = obs_shape
        self._activation = activation
        self._hidden_size_list = hidden_size_list

        # Build conv layers WITHOUT activation (activation is separate in actor Sequential)
        layers = []
        input_size = obs_shape[0]  # in_channel
        for i in range(len(hidden_size_list)):
            layers.append(nn.Conv2d(input_size, hidden_size_list[i], kernel_size[i], stride[i]))
            input_size = hidden_size_list[i]

        layers.append(nn.Flatten())
        self.main = nn.Sequential(*layers)

        flatten_size = self._get_flatten_size()
        self.mid = nn.Linear(flatten_size, hidden_size_list[-1])

    def _get_flatten_size(self) -> int:
        test_data = torch.randn(1, *self._obs_shape)
        with torch.no_grad():
            output = self.main(test_data)
        return output.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.main(x)
        x = self.mid(x)
        return x


class ReparameterizationHeadASAPRL(nn.Module):
    """
    Reparameterization head matching ASAPRL checkpoint structure.

    Structure from checkpoint:
    - main.0: Linear(64, 64)
    - mu: Linear(64, action_shape)
    - log_sigma_layer: Linear(64, action_shape)
    """

    def __init__(self, hidden_size: int, action_shape: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(hidden_size, hidden_size)
        )
        self.mu = nn.Linear(hidden_size, action_shape)
        self.log_sigma_layer = nn.Linear(hidden_size, action_shape)

    def forward(self, x: torch.Tensor) -> dict:
        x = self.main(x)
        mu = self.mu(x)
        log_sigma = self.log_sigma_layer(x)
        sigma = torch.exp(log_sigma)
        return {'mu': mu, 'sigma': sigma}


if HAS_DING:
    class ConvQAC(ContinuousQAC):
        """
        Convolutional Q-Actor-Critic model using ding's ContinuousQAC.
        """
        pass
else:
    # Fallback implementation without ding
    class ConvQAC(nn.Module):
        """
        Standalone ConvQAC without ding dependency.
        Matches the exact structure from ASAPRL checkpoint.

        Actor Sequential:
        - 0: ConvEncoderASAPRL
        - 1: ReLU activation
        - 2: ReparameterizationHeadASAPRL
        """

        def __init__(
                self,
                obs_shape: Union[int, Sequence],
                action_shape: Union[int, Sequence],
                action_space: str = 'reparameterization',
                encoder_hidden_size_list: Sequence = (128, 128, 64),
                twin_critic: bool = False,
                actor_head_hidden_size: int = 64,
                actor_head_layer_num: int = 1,
        ) -> None:
            super(ConvQAC, self).__init__()

            if isinstance(obs_shape, int):
                obs_shape = (obs_shape,)

            self._obs_shape = obs_shape
            self._action_shape = action_shape
            self._action_space = action_space

            # Build actor as Sequential to match checkpoint structure
            # 0: ConvEncoder (main + mid)
            # 1: ReLU activation
            # 2: ReparameterizationHead (main + mu + log_sigma_layer)
            self.actor = nn.Sequential(
                ConvEncoderASAPRL(
                    obs_shape=obs_shape,
                    hidden_size_list=encoder_hidden_size_list,
                ),
                nn.ReLU(),
                ReparameterizationHeadASAPRL(
                    hidden_size=encoder_hidden_size_list[-1],
                    action_shape=action_shape
                )
            )

        def forward(self, x: torch.Tensor) -> dict:
            # Match the compute_actor output format
            output = self.actor(x)
            # Return format: {'logit': [mu, sigma]} for reparameterization
            return {'logit': [output['mu'], output['sigma']]}


def get_prior_network(load_ckpt_path: str, action_shape: int = 3) -> ConvQAC:
    """
    Load pretrained ASAPRL prior network.

    Args:
        load_ckpt_path: Path to the checkpoint file
        action_shape: Number of action dimensions

    Returns:
        ConvQAC model with loaded weights
    """
    # Match checkpoint structure exactly
    model_config = dict(
        obs_shape=(5, 200, 200),
        action_shape=action_shape,
        encoder_hidden_size_list=[128, 128, 64],
    )

    model = ConvQAC(
        obs_shape=model_config['obs_shape'],
        action_shape=model_config['action_shape'],
        action_space='reparameterization',
        encoder_hidden_size_list=model_config['encoder_hidden_size_list'],
    )

    if load_ckpt_path is not None:
        import os
        if os.path.exists(load_ckpt_path):
            if torch.cuda.is_available():
                checkpoint = torch.load(load_ckpt_path)
            else:
                checkpoint = torch.load(load_ckpt_path, map_location=torch.device('cpu'))

            # Extract actor weights from checkpoint
            if 'model' in checkpoint:
                actor_state_dict = {}
                for key, value in checkpoint['model'].items():
                    if key.startswith('actor.'):
                        # Remove 'actor.' prefix to match model.actor structure
                        new_key = key[6:]
                        actor_state_dict[new_key] = value

                if actor_state_dict:
                    try:
                        model.actor.load_state_dict(actor_state_dict)
                        print(f"Successfully loaded actor weights from {load_ckpt_path}")
                    except RuntimeError as e:
                        print(f"Error loading weights: {e}")
                        raise
                else:
                    print(f"Warning: No actor weights found in {load_ckpt_path}")
            else:
                model.actor.load_state_dict(checkpoint)

    return model
