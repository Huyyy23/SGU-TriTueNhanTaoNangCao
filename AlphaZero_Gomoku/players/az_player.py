from __future__ import annotations

import math
import time
import warnings

import torch

import numpy as np

from az.mcts import MCTS, NativeMCTS
from az.model import load_checkpoint
from config import DEFAULT_CONFIG
from gomoku.board import SIZE


class AZPlayer:
    """AlphaZero agent: PUCT search driven by a checkpoint, one leaf per inference call."""

    def __init__(self, checkpoint, rules, cfg: dict | None = None, time_budget_sec: float | None = None, seed: int | None = None, device=None) -> None:
        if time_budget_sec is not None and (not math.isfinite(time_budget_sec) or time_budget_sec <= 0):
            raise ValueError("time_budget_sec must be finite and positive")
        if device is None and not torch.cuda.is_available():
            warnings.warn("CUDA is unavailable; AlphaZero is using CPU inference.", RuntimeWarning, stacklevel=2)
        self.model, self.checkpoint_meta = load_checkpoint(checkpoint, device=device)
        self.rules = rules
        self.cfg = {**DEFAULT_CONFIG, **(cfg or {})}
        self.time_budget_sec = time_budget_sec
        self.mcts_backend = self.cfg.get("mcts_backend", "python")
        self.rng = np.random.default_rng(seed)
        self.nn_calls = 0
        self.simulations_run = 0
        self.nodes_visited = 0
        self.last_override_applied = False
        self.last_override_reason = None

    def select_move(self, board) -> tuple[int, int]:
        """Use fixed simulations, or run complete simulations until the deadline."""
        self.nn_calls = 0
        self.simulations_run = 0
        self.nodes_visited = 0
        self.last_override_applied = False
        self.last_override_reason = None
        deadline = None if self.time_budget_sec is None else time.monotonic() + float(self.time_budget_sec)
        mcts_cls = NativeMCTS if self.mcts_backend == "cpp" else MCTS
        mcts = mcts_cls(
            rules=self.rules,
            n_simulations=int(self.cfg["n_simulations"]),
            c_puct=float(self.cfg["c_puct"]),
            dirichlet_alpha=float(self.cfg["dirichlet_alpha"]),
            dirichlet_eps=float(self.cfg["dirichlet_eps"]),
            root_noise=False,
            rng=self.rng,
        )
        mcts.reset(board)

        gui_stop = getattr(self, "_gui_stop", None)
        gui_enabled = callable(gui_stop)
        simulation_limit = min(200, int(self.cfg["n_simulations"])) if gui_enabled else int(self.cfg["n_simulations"])
        best_move = None
        while (mcts.simulations_done < simulation_limit if gui_enabled else deadline is None or time.monotonic() < deadline):
            if gui_enabled and gui_stop():
                break
            if gui_enabled:
                mcts.n_simulations = min(simulation_limit, mcts.simulations_done + 1)
            elif deadline is not None:
                # One simulation per request keeps terminal-only paths deadline bounded.
                mcts.n_simulations = mcts.simulations_done + 1
            completed_before = mcts.simulations_done
            request = mcts.request()
            if gui_enabled and mcts.simulations_done > completed_before:
                best_move = self._publish_best_move(mcts)
            if request is None:
                if mcts.root.is_terminal or (not gui_enabled and deadline is None):
                    break
                continue
            if gui_enabled and gui_stop():
                break
            probs, values = self.model.predict(request.planes[np.newaxis, ...])
            if gui_enabled and gui_stop():
                break
            mcts.receive(probs[0], float(values[0]))
            best_move = self._publish_best_move(mcts) if gui_enabled else best_move
        self.nn_calls = mcts.nn_calls
        self.simulations_run = mcts.simulations_done
        # MCTS exposes simulation counts, not terminal-path node visits.
        self.nodes_visited = None if mcts.simulations_done else 0

        if gui_enabled and gui_stop():
            if best_move is not None:
                return divmod(best_move, SIZE)
            fallback = getattr(self, "_gui_fallback", None)
            if fallback is not None:
                return fallback
        if int(mcts.visit_counts().sum()) == 0:
            fallback = getattr(self, "_gui_fallback", None) if gui_enabled else None
            if fallback is not None:
                return fallback
            # Budget ran out before the first leaf: still owed a legal move.
            return divmod(int(self.rng.choice(self.rules.legal_moves(board))), SIZE)
        return divmod(int(mcts.select_move(0.0)), SIZE)

    def _publish_best_move(self, mcts) -> int | None:
        counts = mcts.visit_counts()
        highest = int(counts.max())
        if highest == 0:
            return None
        move = int(np.flatnonzero(counts == highest)[0])
        publish = getattr(self, "_gui_publish", None)
        if callable(publish):
            publish(divmod(move, SIZE))
        return move
