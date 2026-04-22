"""
Base classes for driving policies.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from trajdata import AgentBatch


@dataclass
class PolicyState:
    """Base state class for policies."""
    agent_name: str
    dt: float = 0.1
    initialized: bool = False


class BasePolicy(ABC):
    """
    Abstract base class for driving policies.

    A policy takes the current observation and returns the next action
    (position/velocity/acceleration) for the ego agent.
    """

    def __init__(self, dt: float = 0.1):
        """
        Initialize the policy.

        Args:
            dt: Time step in seconds
        """
        self.dt = dt
        self.state: Optional[PolicyState] = None

    @abstractmethod
    def reset(self, obs: "AgentBatch", ego_idx: int) -> PolicyState:
        """
        Reset the policy state for a new episode.

        Args:
            obs: Initial observation (AgentBatch)
            ego_idx: Index of the ego agent in the batch

        Returns:
            Initial policy state
        """
        pass

    @abstractmethod
    def get_action(self, obs: "AgentBatch", ego_idx: int) -> np.ndarray:
        """
        Compute the next action for the ego agent.

        Args:
            obs: Current observation (AgentBatch)
            ego_idx: Index of the ego agent in the batch

        Returns:
            Action array, typically [x, y, heading] or [acceleration]
        """
        pass

    def update_state(self, **kwargs):
        """Update internal state variables."""
        pass