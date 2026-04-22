"""Top-level system state machine.

    INIT -> ARM -> PATROL <-> ENGAGE
                     |           |
                     +----> RTL -+ ----> LAND -> DISARM -> DONE

E-STOP is reachable from ANY state and latches to ESTOP (operator must clear).
Transitions are validated so the orchestrator can never make an illegal jump.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Set


class SystemState(str, Enum):
    INIT = "INIT"
    ARM = "ARM"
    PATROL = "PATROL"
    ENGAGE = "ENGAGE"
    RTL = "RTL"
    LAND = "LAND"
    DISARM = "DISARM"
    DONE = "DONE"
    ESTOP = "ESTOP"


_ALLOWED: Dict[SystemState, Set[SystemState]] = {
    SystemState.INIT: {SystemState.ARM, SystemState.ESTOP, SystemState.DISARM},
    SystemState.ARM: {SystemState.PATROL, SystemState.RTL, SystemState.ESTOP},
    SystemState.PATROL: {SystemState.ENGAGE, SystemState.RTL, SystemState.ESTOP},
    SystemState.ENGAGE: {SystemState.PATROL, SystemState.RTL, SystemState.ESTOP},
    SystemState.RTL: {SystemState.LAND, SystemState.ESTOP},
    SystemState.LAND: {SystemState.DISARM, SystemState.ESTOP},
    SystemState.DISARM: {SystemState.DONE},
    SystemState.DONE: set(),
    # From ESTOP the operator may only stand down to DISARM/DONE.
    SystemState.ESTOP: {SystemState.DISARM, SystemState.DONE},
}


class IllegalTransition(RuntimeError):
    pass


class SystemStateMachine:
    def __init__(self, state: SystemState = SystemState.INIT):
        self.state = state
        self.history = [state]

    def can(self, target: SystemState) -> bool:
        if target == SystemState.ESTOP:
            return True  # always reachable
        return target in _ALLOWED.get(self.state, set())

    def to(self, target: SystemState) -> None:
        if not self.can(target):
            raise IllegalTransition(f"{self.state} -> {target} not allowed")
        self.state = target
        self.history.append(target)

    def estop(self) -> None:
        self.state = SystemState.ESTOP
        self.history.append(SystemState.ESTOP)
