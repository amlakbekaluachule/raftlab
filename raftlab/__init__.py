"""RaftLab — Raft consensus + deterministic fault-injection simulator."""

from .checker import (
    CheckResult,
    HistoryRecorder,
    Op,
    check_linearizable,
    format_report,
)
from .config import (
    Config,
    Configuration,
    JointConfig,
    config_command,
    is_quorum,
    joint_config_command,
    learner_set,
    member_union,
    parse_config_command,
)
from .invariants import History, InvariantViolation, check_all
from .network import NetworkConfig, NetworkModel
from .raft import (
    LogEntry,
    Message,
    RaftNode,
    Role,
    append_command,
    delete_command,
    noop_command,
    session_command,
    set_command,
)
from .report import MutantResult, SeedResult, SweepReport, generate_report, run_sweep
from .simulator import Metrics, ReadResult, Simulator, chaos_run
from .snapshot import Snapshot, SnapshotReceiver

__version__ = "2.0.0"
__all__ = [
    "CheckResult",
    "Config",
    "Configuration",
    "History",
    "InvariantViolation",
    "JointConfig",
    "LogEntry",
    "Message",
    "Metrics",
    "MutantResult",
    "NetworkConfig",
    "NetworkModel",
    "RaftNode",
    "ReadResult",
    "Role",
    "SeedResult",
    "Simulator",
    "Snapshot",
    "SnapshotReceiver",
    "SweepReport",
    "chaos_run",
    "append_command",
    "check_all",
    "check_linearizable",
    "format_report",
    "HistoryRecorder",
    "Op",
    "config_command",
    "delete_command",
    "generate_report",
    "is_quorum",
    "joint_config_command",
    "learner_set",
    "member_union",
    "noop_command",
    "parse_config_command",
    "run_sweep",
    "session_command",
    "set_command",
]
