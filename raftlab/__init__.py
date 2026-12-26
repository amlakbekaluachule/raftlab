"""RaftLab — Raft consensus + deterministic fault-injection simulator."""

from .invariants import History, InvariantViolation, check_all
from .raft import (
    LogEntry,
    Message,
    RaftNode,
    Role,
    delete_command,
    noop_command,
    set_command,
)
from .simulator import Metrics, NetworkConfig, Simulator, chaos_run

__version__ = "1.0.0"
__all__ = [
    "History",
    "InvariantViolation",
    "LogEntry",
    "Message",
    "Metrics",
    "NetworkConfig",
    "RaftNode",
    "Role",
    "Simulator",
    "chaos_run",
    "check_all",
    "delete_command",
    "noop_command",
    "set_command",
]
