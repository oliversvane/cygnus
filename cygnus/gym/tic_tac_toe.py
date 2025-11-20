from dataclasses import dataclass
from typing import Optional, List


@dataclass(frozen=True)
class Piece:
    symbol: str  # 'X' or 'O'

    def __str__(self) -> str:
        return self.symbol

    @staticmethod
    def X() -> "Piece":
        return Piece("X")

    @staticmethod
    def O() -> "Piece":
        return Piece("O")


@dataclass
class Move:
    row: int
    col: int


class Game:
    def __init__(self) -> None:
        self.board: List[List[Optional[Piece]]] = [
            [None for _ in range(3)] for _ in range(3)
        ]
        self.current_player: Piece = Piece.X()
        self.winner: Optional[Piece] = None
        self.moves_played: int = 0

    def switch_player(self) -> None:
        self.current_player = (
            Piece.O() if self.current_player.symbol == "X" else Piece.X()
        )

    def is_valid_move(self, move: Move) -> bool:
        return (
            0 <= move.row < 3
            and 0 <= move.col < 3
            and self.board[move.row][move.col] is None
        )

    def make_move(self, move: Move) -> bool:
        """
        Attempt to place the current player's piece at (row, col).
        Returns True if the move was made, False if invalid or game is over.
        """
        if self.winner is not None:
            return False  # Game already won
        if not self.is_valid_move(move):
            return False

        self.board[move.row][move.col] = self.current_player
        self.moves_played += 1

        if self.check_winner(move):
            self.winner = self.current_player
        elif self.is_draw():
            self.winner = None  # explicitly mark as draw (no winner)
        else:
            self.switch_player()

        return True

    def is_draw(self) -> bool:
        return self.moves_played == 9 and self.winner is None

    def check_winner(self, move: Move) -> bool:
        """
        Check if the current player has won after placing at (last_row, last_col).
        We only need to check row, column, and diagonals involving that move.
        """
        sym = self.current_player.symbol
        b = self.board

        # Check row
        if all(
            b[move.row][c] is not None and b[move.row][c].symbol == sym
            for c in range(3)
        ):
            return True

        # Check column
        if all(
            b[r][move.col] is not None and b[r][move.col].symbol == sym
            for r in range(3)
        ):
            return True

        # Check main diagonal if needed
        if move.row == move.col:
            if all(b[i][i] is not None and b[i][i].symbol == sym for i in range(3)):
                return True

        # Check anti-diagonal if needed
        if move.row + move.col == 2:
            if all(
                b[i][2 - i] is not None and b[i][2 - i].symbol == sym for i in range(3)
            ):
                return True

        return False

    def __str__(self) -> str:
        def cell_to_char(cell: Optional[Piece]) -> str:
            return cell.symbol if cell is not None else " "

        rows = []
        for r in range(3):
            row_str = " | ".join(cell_to_char(self.board[r][c]) for c in range(3))
            rows.append(row_str)
        return "\n---------\n".join(rows)
