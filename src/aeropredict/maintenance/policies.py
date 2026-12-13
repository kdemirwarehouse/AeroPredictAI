"""Maintenance policies behind one causal interface (ADR 020).

A policy answers ``decide(history) -> maintenance cycle or None``. ``history`` holds the
estimates, interval lower bounds, and warning flags of cycles 1 to ``c`` of one engine, where
``c`` is the cycle that just ended, and nothing later: the simulator slices the arrays, so a
policy cannot read the future by construction. The returned value is the cycle at which the
engine is taken in for maintenance; the simulator never allows it to be earlier than ``c + L``
(the planning time). The first answer that is not ``None`` is final.

Only the oracle (P5) is built with the true lifetime. NumPy only: no torch.
"""

from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np
from numpy.typing import NDArray

LEAD = 10  # planning time L in cycles (ADR 020)
WARNING_RUN = 5  # consecutive warned cycles before P4 stops trusting the model (ADR 020)
POLICIES = ("P0", "P1", "P2", "P3", "P4", "P5")
POLICY_LABELS = {
    "P0": "reactive",
    "P1": "fixed interval",
    "P2": "point estimate",
    "P3": "interval lower bound",
    "P4": "interval + warning",
    "P5": "oracle",
}


@dataclass(frozen=True, slots=True)
class History:
    """What a policy may see at the end of cycle ``c``: cycles 1 to ``c`` and nothing later."""

    prediction: NDArray[np.float64]  # RUL estimate of each cycle
    lower: NDArray[np.float64]  # lower bound of the 90% interval of each cycle
    warning: NDArray[np.bool_]  # unfamiliar-input warning of each cycle

    @property
    def cycle(self) -> int:
        """The cycle that just ended (the history length)."""
        return len(self.prediction)


class Policy(Protocol):
    """The common interface of every maintenance policy."""

    name: str

    def decide(self, history: History) -> int | None:
        """Return the maintenance cycle to commit to now, or None to keep running."""
        ...


def warning_run_end(warning: NDArray, run: int = WARNING_RUN) -> int | None:
    """Cycle at which the first run of ``run`` consecutive warned cycles completes, or None."""
    flags = np.asarray(warning, dtype=bool)
    if run < 1:
        raise ValueError("run must be positive")
    if len(flags) < run:
        return None
    sums = np.convolve(flags.astype(np.int64), np.ones(run, dtype=np.int64), mode="valid")
    hits = np.flatnonzero(sums == run)
    return int(hits[0]) + run if len(hits) else None


@dataclass(frozen=True)
class Reactive:
    """P0: never maintain; every engine runs until it fails."""

    name: ClassVar[str] = "P0"

    def decide(self, history: History) -> int | None:
        """Never decide."""
        return None


@dataclass(frozen=True)
class FixedInterval:
    """P1: every engine is scheduled for maintenance at cycle ``interval``.

    The schedule exists from the first cycle, so it is returned at the first query.
    """

    interval: int
    name: ClassVar[str] = "P1"

    def decide(self, history: History) -> int | None:
        """Return the fixed maintenance cycle."""
        return self.interval


@dataclass(frozen=True)
class PointEstimate:
    """P2: decide when the estimated RUL falls to ``threshold`` or below."""

    threshold: float
    lead: int = LEAD
    name: ClassVar[str] = "P2"

    def decide(self, history: History) -> int | None:
        """Maintain ``lead`` cycles after the first estimate at or below the threshold."""
        if history.prediction[-1] <= self.threshold:
            return history.cycle + self.lead
        return None


@dataclass(frozen=True)
class IntervalLowerBound:
    """P3: decide when the lower bound of the M4 90% interval falls to ``threshold`` or below."""

    threshold: float
    lead: int = LEAD
    name: ClassVar[str] = "P3"

    def decide(self, history: History) -> int | None:
        """Maintain ``lead`` cycles after the first lower bound at or below the threshold."""
        if history.lower[-1] <= self.threshold:
            return history.cycle + self.lead
        return None


@dataclass(frozen=True)
class IntervalWithWarning:
    """P4: P3, but five consecutive warned cycles hand the engine over to the P1 rule.

    ``decide`` looks at the trailing run of the history it is given; the simulator asks at every
    cycle, so the first completed run is caught when it completes, and the answer it gives is
    final. If the P3 trigger and the fallback fall on the same cycle, the fallback applies.
    """

    threshold: float
    interval: int
    lead: int = LEAD
    run: int = WARNING_RUN
    name: ClassVar[str] = "P4"

    def decide(self, history: History) -> int | None:
        """Fall back to the fixed schedule after a run of warnings, else apply P3."""
        cycle = history.cycle
        if cycle >= self.run and bool(history.warning[cycle - self.run :].all()):
            return max(self.interval, cycle + self.lead)
        if history.lower[-1] <= self.threshold:
            return cycle + self.lead
        return None


@dataclass(frozen=True)
class Oracle:
    """P5: knows the true lifetime and decides at cycle ``lifetime - L - 1`` (the only
    policy allowed to use the future; it bounds what any policy can achieve)."""

    lifetime: int
    lead: int = LEAD
    name: ClassVar[str] = "P5"

    def decide(self, history: History) -> int | None:
        """Maintain at the last cycle before failure, the latest one still in time."""
        if history.cycle >= self.lifetime - self.lead - 1:
            return self.lifetime - 1
        return None
