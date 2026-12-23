"""UI logic, driven by synthetic events under SDL's dummy video driver."""

import chess
import pytest

pygame = pytest.importorskip("pygame", reason="needs the optional `ui` extra")

from chess_platform.engines import GreedyEngine, RandomEngine  # noqa: E402
from chess_platform.ui.app import HEIGHT, WIDTH, ChessApp  # noqa: E402


@pytest.fixture(autouse=True)
def _pygame():
    pygame.init()
    yield
    pygame.quit()


def click(app: ChessApp, square: chess.Square) -> None:
    pos = app.square_rect(square).center
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos))


def drag(app: ChessApp, start: chess.Square, end: chess.Square) -> None:
    a, b = app.square_rect(start).center, app.square_rect(end).center
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=a))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=b, rel=(0, 0), buttons=(1, 0, 0)))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=b))


@pytest.mark.parametrize("flipped", [False, True])
def test_square_geometry_round_trips(flipped):
    app = ChessApp(None, None, flipped=flipped)
    for square in chess.SQUARES:
        assert app.square_at(app.square_rect(square).center) == square
    app.shutdown()


def test_click_click_and_drag_moves_then_engine_replies():
    app = ChessApp(None, GreedyEngine(seed=0))
    click(app, chess.E2)
    assert app.selected == chess.E2
    click(app, chess.E4)
    assert app.board.move_stack == [chess.Move.from_uci("e2e4")]
    app.wait_for_engine()
    assert len(app.board.move_stack) == 2

    drag(app, chess.G1, chess.F3)
    assert app.board.move_stack[2] == chess.Move.from_uci("g1f3")
    app.shutdown()


def test_illegal_click_does_nothing_and_cannot_move_for_engine():
    app = ChessApp(None, RandomEngine(seed=0))
    click(app, chess.E2)
    click(app, chess.E5)
    assert app.board.move_stack == []
    assert app.selected is None
    app.shutdown()

    app = ChessApp(RandomEngine(seed=0), None)  # engine to move: board ignores clicks
    click(app, chess.E2)
    assert app.selected is None
    app.shutdown()


def test_promotion_picker():
    app = ChessApp(None, None, start_fen="4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
    click(app, chess.B7)
    click(app, chess.B8)
    assert app.promotion is not None and not app.board.move_stack
    knight_rect = dict(app.promotion_rects())[chess.KNIGHT]
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=knight_rect.center))
    assert app.board.move_stack == [chess.Move.from_uci("b7b8n")]
    app.shutdown()


def test_undo_returns_to_humans_turn_and_drops_stale_engine_moves():
    app = ChessApp(None, RandomEngine(seed=0))
    click(app, chess.E2)
    click(app, chess.E4)
    app.wait_for_engine()
    assert len(app.board.move_stack) == 2
    app.undo()
    assert app.board.move_stack == [] and app.board.turn == chess.WHITE

    click(app, chess.D2)
    click(app, chess.D4)
    app.update()  # engine request in flight
    assert app.pending is not None
    app.undo()  # ...then taken back before it lands
    assert app.pending is None
    app.update()
    assert app.board.move_stack == []
    app.shutdown()


def test_draw_and_record():
    app = ChessApp(GreedyEngine(seed=0), None)
    surface = pygame.Surface((WIDTH, HEIGHT))
    app.draw(surface)
    for san in ["e4", "f6", "d4", "g5", "Qh5#"]:
        app.board.push_san(san)
    app._after_change()
    app.draw(surface)
    assert app.status_text() == "Checkmate: White wins"
    record = app.record()
    assert (record.result, record.white, record.black) == ("1-0", "greedy", "Human")
    app.shutdown()
