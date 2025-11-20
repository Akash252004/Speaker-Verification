from dataclasses import dataclass, field
from typing import List
import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


@dataclass
class GateConfig:
    open_thresh: float = 0.42
    close_thresh: float = 0.38
    queue_size: int = 4
    open_votes_needed: int = 3


@dataclass
class GateState:
    is_open: bool = False
    recent_scores: List[float] = field(default_factory=list)


def update_gate(state: GateState, cfg: GateConfig, score: float) -> GateState:
    q = state.recent_scores + [score]
    if len(q) > cfg.queue_size:
        q = q[-cfg.queue_size:]
    # Hysteresis
    if state.is_open:
        # Close when 2 consecutive < close_thresh
        if len(q) >= 2 and q[-1] < cfg.close_thresh and q[-2] < cfg.close_thresh:
            return GateState(is_open=False, recent_scores=q)
        return GateState(is_open=True, recent_scores=q)
    else:
        # Open when >= open_votes_needed scores >= open_thresh
        votes = sum(s >= cfg.open_thresh for s in q)
        if votes >= cfg.open_votes_needed:
            return GateState(is_open=True, recent_scores=q)
        return GateState(is_open=False, recent_scores=q)


