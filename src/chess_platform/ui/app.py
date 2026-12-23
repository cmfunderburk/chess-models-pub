"""pygame-ce board: a human against any engine, two humans, or two engines to watch.

`ChessApp` holds the game and draws it. `run()` owns the window and event loop.
Engines think in a worker thread so the window stays responsive. Each request
carries a generation number, and undo or new game bumps it, so a move that
arrives after the position changed is dropped.

Controls: click or drag to move. N new game, U undo, F flip, S save PGN,
Space pause/resume, Esc cancel selection.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import chess
import pygame

from ..engines.base import Engine, Limits
from ..game import GameRecord
from ..rules import outcome, termination_text
from .pieces import load_piece_images

SQ = 80
BOARD_PX = 8 * SQ
PANEL_W = 300
WIDTH, HEIGHT = BOARD_PX + PANEL_W, BOARD_PX

LIGHT = (240, 217, 181)
DARK = (181, 136, 99)
LAST_MOVE = (205, 210, 106, 140)
SELECTED = (20, 85, 30, 110)
TARGET = (20, 85, 30, 90)
CHECK = (225, 40, 40, 170)
PANEL_BG = (38, 36, 33)
TEXT = (225, 222, 215)
MUTED = (150, 146, 140)
ACCENT = (150, 190, 90)
BUTTON = (68, 65, 60)
BUTTON_HOVER = (92, 88, 82)

PROMOTION_ORDER = [chess.QUEEN, chess.KNIGHT, chess.ROOK, chess.BISHOP]
SAVE_DIR = Path("runs/games")
DEFAULT_LIMITS = Limits(movetime=0.5)


@dataclass
class Button:
    label: Callable[[], str]
    rect: pygame.Rect
    action: Callable[[], None]


@dataclass
class PromotionChoice:
    to_square: chess.Square
    moves: dict[chess.PieceType, chess.Move]


class ChessApp:
    def __init__(
        self,
        white: Engine | None,
        black: Engine | None,
        *,
        limits: Limits = DEFAULT_LIMITS,
        start_fen: str | None = None,
        flipped: bool | None = None,
        watch_delay: float = 0.4,
        on_change_bot: Callable[[], None] | None = None,
    ) -> None:
        """white/black: an Engine, or None for a human at the board."""
        self.players: dict[chess.Color, Engine | None] = {chess.WHITE: white, chess.BLACK: black}
        self.limits = limits
        self.start_fen = start_fen or chess.STARTING_FEN
        self.watch_delay = watch_delay
        self.on_change_bot = on_change_bot
        # Put a lone human at the bottom of the board.
        self.flipped = flipped if flipped is not None else (white is not None and black is None)

        self.board = chess.Board(self.start_fen)
        self.selected: chess.Square | None = None
        self.dragging = False
        self.drag_pos = (0, 0)
        self.promotion: PromotionChoice | None = None
        self.paused = False
        self.message = ""
        self.running = True

        self.generation = 0
        self.pending: tuple[int, Future[chess.Move]] | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")
        self.last_move_time = time.monotonic()

        self.outcome: chess.Outcome | None = None
        self.san_moves: list[str] = []
        self._after_change()

        self.pieces: dict[str, pygame.Surface] | None = None
        self.fonts: dict[str, pygame.font.Font] = {}
        self.buttons = self._make_buttons()

    # ---- game state -------------------------------------------------------

    def player_name(self, color: chess.Color) -> str:
        engine = self.players[color]
        return "Human" if engine is None else engine.name

    @property
    def human_to_move(self) -> bool:
        return self.outcome is None and self.players[self.board.turn] is None

    @property
    def watching(self) -> bool:
        return all(p is not None for p in self.players.values())

    def _after_change(self) -> None:
        self.outcome = outcome(self.board)
        replay = chess.Board(self.start_fen)
        self.san_moves = []
        for move in self.board.move_stack:
            self.san_moves.append(replay.san(move))
            replay.push(move)
        self.last_move_time = time.monotonic()

    def _invalidate_pending(self) -> None:
        self.generation += 1
        self.pending = None

    def push(self, move: chess.Move) -> None:
        self.board.push(move)
        self.selected = None
        self.promotion = None
        self._after_change()

    def targets(self, from_square: chess.Square) -> set[chess.Square]:
        return {m.to_square for m in self.board.legal_moves if m.from_square == from_square}

    def try_move(self, from_square: chess.Square, to_square: chess.Square) -> None:
        moves = [
            m
            for m in self.board.legal_moves
            if m.from_square == from_square and m.to_square == to_square
        ]
        self.selected = None
        if not moves:
            return
        if moves[0].promotion is not None:
            self.promotion = PromotionChoice(to_square, {m.promotion: m for m in moves})
            return
        self.push(moves[0])

    def new_game(self) -> None:
        self._invalidate_pending()
        self.board = chess.Board(self.start_fen)
        self.selected = self.promotion = None
        self.paused = False
        self.message = ""
        for engine in self._engines():
            engine.new_game()
        self._after_change()

    def undo(self) -> None:
        """Take back to the human's previous turn, or one ply when watching."""
        self._invalidate_pending()
        self.selected = self.promotion = None
        if not self.board.move_stack:
            return
        self.board.pop()
        if self.watching:
            self.paused = True
        elif any(p is not None for p in self.players.values()):
            while self.board.move_stack and self.players[self.board.turn] is not None:
                self.board.pop()
        self._after_change()

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.last_move_time = time.monotonic()

    def flip(self) -> None:
        self.flipped = not self.flipped

    def record(self) -> GameRecord:
        result, termination = "*", "unterminated"
        if self.outcome is not None:
            result = self.outcome.result()
            termination = termination_text(self.outcome.termination)
        return GameRecord(
            white=self.player_name(chess.WHITE),
            black=self.player_name(chess.BLACK),
            result=result,
            termination=termination,
            moves=list(self.board.move_stack),
            start_fen=self.start_fen,
        )

    def save_pgn(self, directory: Path = SAVE_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{dt.datetime.now():%Y%m%d-%H%M%S}.pgn"
        path.write_text(self.record().pgn(Event="chess-play") + "\n")
        self.message = f"Saved {path}"
        return path

    # ---- engine turns -----------------------------------------------------

    def update(self) -> None:
        """Collect a finished engine move, or start the next engine request."""
        if self.pending is not None:
            generation, future = self.pending
            if not future.done():
                return
            self.pending = None
            if generation != self.generation:
                return
            engine = self.players[self.board.turn]
            name = engine.name if engine else "engine"
            try:
                move = future.result()
            except Exception as exc:  # noqa: BLE001 - surface any engine failure in the UI
                self.message = f"{name} failed: {exc}"
                self.paused = True
                return
            if self.board.is_legal(move):
                self.push(move)
            else:
                self.message = f"{name} played illegal move {move.uci()}"
                self.paused = True
            return

        if self.outcome is not None or self.paused or self.promotion is not None:
            return
        engine = self.players[self.board.turn]
        if engine is None:
            return
        if self.watching and time.monotonic() - self.last_move_time < self.watch_delay:
            return
        future = self.executor.submit(engine.choose, self.board.copy(), self.limits)
        self.pending = (self.generation, future)

    def wait_for_engine(self, timeout: float = 30.0) -> None:
        """Block until the in-flight engine move (if any) is applied. For tests and scripts."""
        deadline = time.monotonic() + timeout
        self.update()
        while self.pending is not None:
            if time.monotonic() > deadline:
                raise TimeoutError("engine did not move in time")
            time.sleep(0.005)
            self.update()

    def _engines(self) -> list[Engine]:
        unique: list[Engine] = []
        for engine in self.players.values():
            if engine is not None and all(engine is not e for e in unique):
                unique.append(engine)
        return unique

    def shutdown(self) -> None:
        self._invalidate_pending()
        self.executor.shutdown(wait=True, cancel_futures=True)
        for engine in self._engines():
            engine.close()

    # ---- geometry ---------------------------------------------------------

    def square_rect(self, square: chess.Square) -> pygame.Rect:
        file, rank = chess.square_file(square), chess.square_rank(square)
        col, row = (7 - file, rank) if self.flipped else (file, 7 - rank)
        return pygame.Rect(col * SQ, row * SQ, SQ, SQ)

    def square_at(self, pos: tuple[int, int]) -> chess.Square | None:
        x, y = pos
        if not (0 <= x < BOARD_PX and 0 <= y < BOARD_PX):
            return None
        col, row = x // SQ, y // SQ
        file, rank = (7 - col, row) if self.flipped else (col, 7 - row)
        return chess.square(file, rank)

    def promotion_rects(self) -> list[tuple[chess.PieceType, pygame.Rect]]:
        """The picker is a column of four squares running from the promotion square
        toward the middle of the board, the way lichess draws it."""
        assert self.promotion is not None
        base = self.square_rect(self.promotion.to_square)
        step = SQ if base.top == 0 else -SQ
        return [(pt, base.move(0, i * step)) for i, pt in enumerate(PROMOTION_ORDER)]

    # ---- input ------------------------------------------------------------

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            self._handle_key(event.key)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if event.pos[0] >= BOARD_PX:
                for button in self.buttons:
                    if button.rect.collidepoint(event.pos):
                        button.action()
            else:
                self._board_down(event.pos)
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.drag_pos = event.pos
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._board_up(event.pos)

    def _handle_key(self, key: int) -> None:
        actions = {
            pygame.K_n: self.new_game,
            pygame.K_u: self.undo,
            pygame.K_f: self.flip,
            pygame.K_s: self.save_pgn,
            pygame.K_SPACE: self.toggle_pause,
        }
        if self.on_change_bot is not None:
            actions[pygame.K_b] = self.on_change_bot
        if key in actions:
            actions[key]()
        elif key == pygame.K_ESCAPE:
            self.selected = self.promotion = None
            self.dragging = False

    def _board_down(self, pos: tuple[int, int]) -> None:
        if self.promotion is not None:
            for piece_type, rect in self.promotion_rects():
                if rect.collidepoint(pos):
                    self.push(self.promotion.moves[piece_type])
                    return
            self.promotion = None  # clicking elsewhere cancels
            return
        if not self.human_to_move:
            return
        square = self.square_at(pos)
        if square is None:
            self.selected = None
            return
        if self.selected is not None and square in self.targets(self.selected):
            self.try_move(self.selected, square)
            return
        piece = self.board.piece_at(square)
        if piece is not None and piece.color == self.board.turn:
            self.selected = square
            self.dragging = True
            self.drag_pos = pos
        else:
            self.selected = None

    def _board_up(self, pos: tuple[int, int]) -> None:
        if not self.dragging:
            return
        self.dragging = False
        square = self.square_at(pos)
        if self.selected is None or square == self.selected:
            return  # a click: keep the selection for click-click moves
        if square is not None and square in self.targets(self.selected):
            self.try_move(self.selected, square)
        else:
            self.selected = None

    # ---- drawing ----------------------------------------------------------

    def _ensure_assets(self) -> None:
        if self.pieces is not None:
            return
        self.pieces = load_piece_images(SQ)
        if pygame.display.get_surface() is not None:
            self.pieces = {k: v.convert_alpha() for k, v in self.pieces.items()}
        names = "dejavusans,notosans,freesans,arial"
        self.fonts = {
            "coord": pygame.font.SysFont(names, 13, bold=True),
            "small": pygame.font.SysFont(names, 14),
            "body": pygame.font.SysFont(names, 17),
            "name": pygame.font.SysFont(names, 18, bold=True),
        }

    def draw(self, surface: pygame.Surface) -> None:
        self._ensure_assets()
        self._draw_board(surface)
        self._draw_panel(surface)

    def _overlay(self, surface: pygame.Surface, rect: pygame.Rect, rgba) -> None:
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        layer.fill(rgba)
        surface.blit(layer, rect.topleft)

    def _draw_board(self, surface: pygame.Surface) -> None:
        assert self.pieces is not None
        for square in chess.SQUARES:
            rect = self.square_rect(square)
            surface.fill(LIGHT if self._is_light(square) else DARK, rect)

        if self.board.move_stack:
            last = self.board.peek()
            for sq in (last.from_square, last.to_square):
                self._overlay(surface, self.square_rect(sq), LAST_MOVE)
        if self.selected is not None:
            self._overlay(surface, self.square_rect(self.selected), SELECTED)
        if self.board.is_check():
            king = self.board.king(self.board.turn)
            if king is not None:
                rect = self.square_rect(king)
                layer = pygame.Surface(rect.size, pygame.SRCALPHA)
                pygame.draw.circle(layer, CHECK, (SQ // 2, SQ // 2), SQ // 2)
                surface.blit(layer, rect.topleft)

        self._draw_coordinates(surface)

        for square, piece in self.board.piece_map().items():
            if self.dragging and square == self.selected:
                continue
            surface.blit(self.pieces[piece.symbol()], self.square_rect(square))

        if self.selected is not None:
            for target in self.targets(self.selected):
                rect = self.square_rect(target)
                layer = pygame.Surface(rect.size, pygame.SRCALPHA)
                if self.board.piece_at(target) is not None or self.board.is_en_passant(
                    chess.Move(self.selected, target)
                ):
                    pygame.draw.circle(layer, TARGET, (SQ // 2, SQ // 2), SQ // 2, width=7)
                else:
                    pygame.draw.circle(layer, TARGET, (SQ // 2, SQ // 2), SQ // 7)
                surface.blit(layer, rect.topleft)

        if self.dragging and self.selected is not None:
            piece = self.board.piece_at(self.selected)
            if piece is not None:
                image = self.pieces[piece.symbol()]
                surface.blit(image, image.get_rect(center=self.drag_pos))

        if self.promotion is not None:
            self._overlay(surface, pygame.Rect(0, 0, BOARD_PX, BOARD_PX), (0, 0, 0, 120))
            color = self.board.turn
            for piece_type, rect in self.promotion_rects():
                pygame.draw.circle(surface, (235, 235, 235), rect.center, SQ // 2 - 2)
                symbol = chess.Piece(piece_type, color).symbol()
                surface.blit(self.pieces[symbol], rect)

    def _draw_coordinates(self, surface: pygame.Surface) -> None:
        """Rank digits down the left edge, file letters along the bottom edge."""
        font = self.fonts["coord"]
        left_file = bottom_rank = 7 if self.flipped else 0
        for i in range(8):
            square = chess.square(left_file, i)
            rect = self.square_rect(square)
            label = font.render(str(i + 1), True, self._label_color(square))
            surface.blit(label, (rect.left + 3, rect.top + 2))

            square = chess.square(i, bottom_rank)
            rect = self.square_rect(square)
            label = font.render(chess.FILE_NAMES[i], True, self._label_color(square))
            surface.blit(label, label.get_rect(bottomright=(rect.right - 3, rect.bottom - 1)))

    @staticmethod
    def _is_light(square: chess.Square) -> bool:
        return (chess.square_file(square) + chess.square_rank(square)) % 2 == 1

    def _label_color(self, square: chess.Square) -> tuple[int, int, int]:
        return DARK if self._is_light(square) else LIGHT

    def status_text(self) -> str:
        if self.outcome is not None:
            reason = termination_text(self.outcome.termination)
            if self.outcome.winner is None:
                return f"Draw by {reason}"
            winner = "White" if self.outcome.winner == chess.WHITE else "Black"
            return f"{reason.capitalize()}: {winner} wins"
        if self.promotion is not None:
            return "Choose a promotion piece"
        side = "White" if self.board.turn == chess.WHITE else "Black"
        if self.pending is not None:
            return f"{self.player_name(self.board.turn)} is thinking..."
        if self.paused:
            return "Paused (Space to resume)"
        check = ", in check" if self.board.is_check() else ""
        return f"{side} to move{check}"

    def _make_buttons(self) -> list[Button]:
        specs = [
            (lambda: "New game (N)", self.new_game),
            (lambda: "Undo (U)", self.undo),
            (lambda: "Flip (F)", self.flip),
            (lambda: "Save PGN (S)", self.save_pgn),
            (lambda: ("Resume" if self.paused else "Pause") + " (Space)", self.toggle_pause),
        ]
        if self.on_change_bot is not None:
            specs.append((lambda: "Change bot (B)", self.on_change_bot))
        pad, gap, h = 16, 8, 34
        w = (PANEL_W - 2 * pad - gap) // 2
        buttons = []
        top = HEIGHT - pad - 3 * h - 2 * gap
        for i, (label, action) in enumerate(specs):
            col, row = i % 2, i // 2
            rect = pygame.Rect(BOARD_PX + pad + col * (w + gap), top + row * (h + gap), w, h)
            buttons.append(Button(label, rect, action))
        return buttons

    def _draw_panel(self, surface: pygame.Surface) -> None:
        x0, pad = BOARD_PX, 16
        surface.fill(PANEL_BG, pygame.Rect(x0, 0, PANEL_W, HEIGHT))
        body, small = self.fonts["body"], self.fonts["small"]

        top_color = chess.WHITE if self.flipped else chess.BLACK
        self._draw_player(surface, top_color, (x0 + pad, pad))

        status = body.render(self.status_text(), True, ACCENT if self.outcome else TEXT)
        surface.blit(status, (x0 + pad, pad + 34))

        # Move list: the most recent moves that fit, two plies per row.
        list_top, row_h = pad + 72, 22
        bottom_player_y = self.buttons[0].rect.top - 76
        rows = max(1, (bottom_player_y - 12 - list_top) // row_h)
        offset = 1 if chess.Board(self.start_fen).turn == chess.BLACK else 0
        plies = ["..."] * offset + self.san_moves
        first_number = chess.Board(self.start_fen).fullmove_number
        pairs = [plies[i : i + 2] for i in range(0, len(plies), 2)]
        start = max(0, len(pairs) - rows)
        for r, pair in enumerate(pairs[start:]):
            y = list_top + r * row_h
            number = small.render(f"{first_number + start + r}.", True, MUTED)
            surface.blit(number, (x0 + pad, y + 2))
            for c, san in enumerate(pair):
                surface.blit(body.render(san, True, TEXT), (x0 + pad + 44 + c * 96, y))

        self._draw_player(surface, not top_color, (x0 + pad, bottom_player_y))

        if self.message:
            message = small.render(self._fit(self.message, small, PANEL_W - 2 * pad), True, MUTED)
            surface.blit(message, (x0 + pad, bottom_player_y + 34))

        mouse = pygame.mouse.get_pos() if pygame.display.get_surface() else (-1, -1)
        for button in self.buttons:
            hover = button.rect.collidepoint(mouse)
            pygame.draw.rect(
                surface, BUTTON_HOVER if hover else BUTTON, button.rect, border_radius=5
            )
            label = body.render(button.label(), True, TEXT)
            surface.blit(label, label.get_rect(center=button.rect.center))

    def _draw_player(
        self, surface: pygame.Surface, color: chess.Color, pos: tuple[int, int]
    ) -> None:
        x, y = pos
        swatch = pygame.Rect(x, y + 3, 16, 16)
        pygame.draw.rect(
            surface,
            (245, 245, 245) if color == chess.WHITE else (20, 20, 20),
            swatch,
            border_radius=3,
        )
        pygame.draw.rect(surface, MUTED, swatch, width=1, border_radius=3)
        font = self.fonts["name"]
        name = self._fit(self.player_name(color), font, PANEL_W - 60)
        to_move = self.outcome is None and self.board.turn == color
        surface.blit(font.render(name, True, TEXT if to_move else MUTED), (x + 26, y))

    @staticmethod
    def _fit(text: str, font: pygame.font.Font, width: int) -> str:
        if font.size(text)[0] <= width:
            return text
        while text and font.size(text + "...")[0] > width:
            text = text[:-1]
        return text + "..."

    # ---- main loop --------------------------------------------------------

    def run_in_window(self, screen: pygame.Surface, clock: pygame.time.Clock) -> None:
        pygame.display.set_caption(
            f"chess-platform: {self.player_name(chess.WHITE)} vs {self.player_name(chess.BLACK)}"
        )
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                self.update()
                self.draw(screen)
                pygame.display.flip()
                clock.tick(60)
        finally:
            self.shutdown()

    def run(self) -> None:
        pygame.init()
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        clock = pygame.time.Clock()
        try:
            self.run_in_window(screen, clock)
        finally:
            pygame.quit()
