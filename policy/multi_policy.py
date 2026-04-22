"""
Multi-Policy Manager for heterogeneous agent simulation.

This module provides a unified interface for controlling multiple agents
with different policies (e.g., ego with ASAPRL, others with Diffusion Model).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, TYPE_CHECKING
from enum import Enum

import numpy as np

if TYPE_CHECKING:
    from trajdata import AgentBatch
    from trajdata.data_structures.state import StateArray

from .base import BasePolicy


class PolicyType(Enum):
    """Available policy types."""
    GROUND_TRUTH = "ground_truth"
    RISK_IDM = "risk_idm"
    ASAPRL = "asaprl"
    DIFFUSER = "diffuser"
    CUSTOM = "custom"


@dataclass
class PolicyAssignment:
    """Assignment of policies to agents."""
    agent_name: str
    policy_type: PolicyType
    policy: Optional[BasePolicy] = None
    policy_kwargs: Dict = field(default_factory=dict)


class MultiPolicyManager:
    """
    Manager for multiple agent policies.

    Supports:
    - Ego agent with custom policy (ASAPRL, RiskIDM, etc.)
    - Non-ego agents with Diffusion Model
    - Fallback to ground truth

    Example:
        >>> from policy import MultiPolicyManager, PolicyType
        >>> from policy import ASAPRLPolicy, DiffuserPolicy
        >>>
        >>> # Create policies
        >>> ego_policy = ASAPRLPolicy(dt=0.1, target_speed=15.0)
        >>> diffuser_policy = DiffuserPolicy(device="cuda", ckpt_path="diffuser.ckpt")
        >>>
        >>> # Create manager
        >>> manager = MultiPolicyManager(
        ...     ego_policy=ego_policy,
        ...     agents_policy=diffuser_policy,
        ... )
        >>>
        >>> # In simulation loop
        >>> for t in range(num_steps):
        ...     actions = manager.get_actions(obs, ego_idx=0)
        ...     obs = sim_scene.step(actions)
    """

    def __init__(
        self,
        ego_policy: Optional[BasePolicy] = None,
        agents_policy: Optional[BasePolicy] = None,
        default_policy_type: PolicyType = PolicyType.GROUND_TRUTH,
        dt: float = 0.1,
    ):
        """
        Initialize MultiPolicyManager.

        Args:
            ego_policy: Policy for ego agent (e.g., ASAPRLPolicy)
            agents_policy: Policy for non-ego agents (e.g., DiffuserPolicy)
            default_policy_type: Default policy type for unassigned agents
            dt: Time step in seconds
        """
        self.ego_policy = ego_policy
        self.agents_policy = agents_policy
        self.default_policy_type = default_policy_type
        self.dt = dt

        # Per-agent policy assignments
        self._agent_assignments: Dict[str, PolicyAssignment] = {}

        # State tracking
        self._ego_idx: Optional[int] = None
        self._initialized = False

    def assign_policy(
        self,
        agent_name: str,
        policy_type: PolicyType,
        policy: Optional[BasePolicy] = None,
        policy_kwargs: Optional[Dict] = None,
    ):
        """
        Assign a policy to a specific agent.

        Args:
            agent_name: Name of the agent
            policy_type: Type of policy
            policy: Policy instance (for custom policies)
            policy_kwargs: Additional arguments for policy
        """
        self._agent_assignments[agent_name] = PolicyAssignment(
            agent_name=agent_name,
            policy_type=policy_type,
            policy=policy,
            policy_kwargs=policy_kwargs or {},
        )

    def get_policy_for_agent(self, agent_name: str) -> PolicyType:
        """Get the policy type assigned to an agent."""
        if agent_name in self._agent_assignments:
            return self._agent_assignments[agent_name].policy_type
        return self.default_policy_type

    def reset(self, obs: "AgentBatch", ego_idx: int):
        """
        Reset all policies for a new episode.

        Args:
            obs: Initial observation
            ego_idx: Index of ego agent
        """
        self._ego_idx = ego_idx
        self._initialized = True

        # Reset ego policy
        if self.ego_policy is not None:
            self.ego_policy.reset(obs, ego_idx)

        # Reset agents policy
        if self.agents_policy is not None:
            self.agents_policy.reset()

    def get_actions(
        self,
        obs: "AgentBatch",
        ego_idx: int,
        use_diffuser_for_agents: bool = True,
    ) -> Dict[str, "StateArray"]:
        """
        Get actions for all agents.

        Args:
            obs: AgentBatch observation
            ego_idx: Index of ego agent
            use_diffuser_for_agents: Whether to use diffuser for non-ego agents

        Returns:
            Dict mapping agent names to StateArray (x, y, z, heading)
        """
        from trajdata.data_structures.state import StateArray

        if not self._initialized or self._ego_idx != ego_idx:
            self.reset(obs, ego_idx)

        actions = {}
        num_agents = len(obs.agent_name)

        # Get ego action
        if self.ego_policy is not None:
            ego_action = self.ego_policy.get_action(obs, ego_idx)  # [x, y, heading]
            ego_state = np.zeros(4)
            ego_state[:2] = ego_action[:2]
            ego_state[2] = 0  # z
            ego_state[3] = ego_action[2]  # heading
            actions[obs.agent_name[ego_idx]] = StateArray.from_array(ego_state, "x,y,z,h")

        # Get actions for other agents
        if use_diffuser_for_agents and self.agents_policy is not None:
            # Use diffusion model for all non-ego agents
            agent_indices = [i for i in range(num_agents) if i != ego_idx]
            if agent_indices:
                agent_actions = self._get_diffuser_actions(obs, agent_indices)
                for idx, action in agent_actions.items():
                    actions[obs.agent_name[idx]] = action
        else:
            # Use ground truth for non-ego agents
            for idx in range(num_agents):
                if idx == ego_idx:
                    continue
                actions[obs.agent_name[idx]] = self._get_ground_truth_action(obs, idx)

        return actions

    def _get_ground_truth_action(
        self,
        obs: "AgentBatch",
        agent_idx: int,
    ) -> "StateArray":
        """Get action from ground truth (follow original trajectory)."""
        from trajdata.data_structures.state import StateArray

        curr_yaw = obs.curr_agent_state[agent_idx].heading.item()
        curr_pos = obs.curr_agent_state[agent_idx].position.numpy()

        if obs.agent_fut_len[agent_idx] >= 1:
            # Get next position from future
            world_from_agent = np.array([
                [np.cos(curr_yaw), -np.sin(curr_yaw)],
                [np.sin(curr_yaw), np.cos(curr_yaw)]
            ])
            fut_pos_agent = obs.agent_fut[agent_idx, 0].position.numpy()
            fut_pos_world = fut_pos_agent @ world_from_agent.T + curr_pos
            fut_heading = obs.agent_fut[agent_idx, 0].heading.item()

            next_state = np.zeros(4)
            next_state[:2] = fut_pos_world
            next_state[2] = 0
            next_state[3] = curr_yaw + fut_heading
        else:
            # No future, stay in place
            next_state = np.array([curr_pos[0], curr_pos[1], 0, curr_yaw])

        return StateArray.from_array(next_state, "x,y,z,h")

    def _get_diffuser_actions(
        self,
        obs: "AgentBatch",
        agent_indices: List[int],
    ) -> Dict[int, "StateArray"]:
        """
        Get actions from diffusion model for specified agents.

        Args:
            obs: AgentBatch observation
            agent_indices: Indices of agents to predict

        Returns:
            Dict mapping agent indices to StateArray
        """
        from trajdata.data_structures.state import StateArray

        # Get predictions from diffuser using the new interface
        try:
            # Use the new get_action_for_agent_batch method
            actions_dict = self.agents_policy.get_action_for_agent_batch(obs, agent_indices)

            # Convert to StateArray format
            result = {}
            for agent_idx, action in actions_dict.items():
                # action is [x, y, heading] in world coordinates
                next_state = np.zeros(4)
                next_state[:2] = action[:2]
                next_state[2] = 0  # z
                next_state[3] = action[2]  # heading
                result[agent_idx] = StateArray.from_array(next_state, "x,y,z,h")

            return result

        except Exception as e:
            # Fallback to ground truth on error
            print(f"Warning: Diffuser prediction failed: {e}, using ground truth")
            return {
                idx: self._get_ground_truth_action(obs, idx)
                for idx in agent_indices
            }
