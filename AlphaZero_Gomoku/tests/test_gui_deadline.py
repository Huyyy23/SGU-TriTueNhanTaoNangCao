import threading
import time

import pygame
import pytest

from gomoku.board import BLACK, WHITE
from gomoku.rules import get_rules
from ui.pygame_frontend import PygameFrontend


@pytest.mark.parametrize("ruleset", ["normal", "renju"])
@pytest.mark.parametrize("publish", [True, False])
def test_gui_deadline_uses_best_or_prepared_fallback(monkeypatch, publish, ruleset):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr("ui.pygame_frontend.secrets.choice", lambda choices: choices[0])
    stopped = threading.Event()

    class SlowPlayer:
        def select_move(self, board):
            if publish:
                self._gui_publish((5, 5))
            while not self._gui_stop():
                time.sleep(0.005)
            stopped.set()
            time.sleep(0.05)
            return (0, 1)

    app = PygameFrontend()
    app.ruleset = ruleset
    app.rules = get_rules(ruleset)
    app.page = "game"
    app.players = {BLACK: SlowPlayer(), WHITE: None}
    app.paused = False
    timed_out = threading.Event()

    def close_after_move():
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if app.board.history and not app._worker_busy:
                break
            time.sleep(0.01)
        else:
            timed_out.set()
        pygame.event.post(pygame.event.Event(pygame.QUIT))

    thread = threading.Thread(target=close_after_move, daemon=True)
    thread.start()
    app.run()
    thread.join(timeout=1)
    assert not timed_out.is_set()
    assert stopped.is_set()
    assert app.board.history == [60 if publish else 0]
    assert 0.9 <= app.last_duration < 1.5
    assert not app._worker_busy


def test_reset_cancels_worker_and_ignores_old_result(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    started = threading.Event()
    release = threading.Event()
    calls = []
    stopped = threading.Event()

    class SlowPlayer:
        def select_move(self, board):
            calls.append(1)
            started.set()
            while not self._gui_stop():
                time.sleep(0.005)
            stopped.set()
            release.wait(2)
            return (5, 5)

    app = PygameFrontend()
    app.page = "game"
    app.players = {BLACK: SlowPlayer(), WHITE: None}
    app._request_ai_move()
    assert started.wait(2)
    app._reset()
    assert stopped.wait(1)
    app._request_ai_move()
    assert calls == [1]
    release.set()
    app.paused = True
    timed_out = threading.Event()

    def close_after_worker():
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if not app._worker_busy:
                break
            time.sleep(0.01)
        else:
            timed_out.set()
        pygame.event.post(pygame.event.Event(pygame.QUIT))

    thread = threading.Thread(target=close_after_worker, daemon=True)
    thread.start()
    app.run()
    thread.join(timeout=1)
    assert not timed_out.is_set()
    assert stopped.is_set()
    assert not app._worker_busy
    assert app.board.history == []
