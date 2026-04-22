"""
Policy module for trajectory simulation.

This module contains various driving policies that can be used
for closed-loop or open-loop simulation.
"""

from .base import BasePolicy, PolicyState
from .risk_idm import RiskIDMPolicy, RiskIDMState
from .ego_selector import select_ego_agent, select_ego_from_scene, EgoSelectionStrategy
from .asaprl import ASAPRLPolicy, ASAPRLState
from .multi_policy import MultiPolicyManager, PolicyType, PolicyAssignment

# Optional: DiffuserPolicy requires tbsim.models.trace
try:
    from .diffuser_policy import DiffuserPolicy, DiffuserAction
    HAS_DIFFUSER = True
except ImportError:
    HAS_DIFFUSER = False
    DiffuserPolicy = None
    DiffuserAction = None

__all__ = [
    "BasePolicy",
    "PolicyState",
    "RiskIDMPolicy",
    "RiskIDMState",
    "ASAPRLPolicy",
    "ASAPRLState",
    "select_ego_agent",
    "select_ego_from_scene",
    "EgoSelectionStrategy",
    "MultiPolicyManager",
    "PolicyType",
    "PolicyAssignment",
    "DiffuserPolicy",
    "DiffuserAction",
    "HAS_DIFFUSER",
]