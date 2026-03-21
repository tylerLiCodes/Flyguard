"""Laser fire-control subsystem — the safety core of Flyguard.

Firing authority lives ONLY here. Every emission is gated by an independent set
of interlocks that ALL must pass (default-deny). See docs/SAFETY.md.
"""

from .interlocks import InterlockContext, InterlockManager, InterlockResult
from .firecontrol import FireControl, FireControlState
from .audit import AuditLog

__all__ = [
    "InterlockContext",
    "InterlockManager",
    "InterlockResult",
    "FireControl",
    "FireControlState",
    "AuditLog",
]
