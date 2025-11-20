from typing import Literal, List, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod


BOARD_SIZE = 8
BOARD_RANGE = tuple(range(BOARD_SIZE))
Coord = Literal[*BOARD_RANGE]


@dataclass
class Position:
    x_position: Coord
    y_position: Coord

    def __post_init__(self):
        if not (0 <= self.x_position <= 7):
            raise ValueError("x_position must be between 0 and 7")
        if not (0 <= self.y_position <= 7):
            raise ValueError("y_position must be between 0 and 7") @ dataclass


class Move:
    old_position: Position
    new_position: Position


class Board:
    def __init__(self):
        self.positions: List[List[None, Piece]] = [[[] * BOARD_SIZE] * BOARD_SIZE]

    def validate_move(move: Move, castle: bool = False) -> bool:
        return True


class Piece:
    def __init__(self, color: Literal["white", "black"], position: Position):
        self.color = color
        self.position: Position = position
        self.history: List[Move] = []
        self.has_moved = False

    def get_legal_moves(board: Board):
        pass

    def apply_move():
        # Move
        # Kill
        # Queen (Upgrade)
        # Castle
        # Check (Mate)
        pass


class SlidingPiece(Piece, ABC):
    @property
    @abstractmethod
    def directions(self) -> List[Tuple[int, int]]:
        """
        Directions this piece can slide in, as (dx, dy) pairs.
        For example:
        - Bishop: [ (1,1), (1,-1), (-1,1), (-1,-1) ]
        - Rook:   [ (1,0), (-1,0), (0,1), (0,-1) ]
        - Queen:  combination of both
        """
        pass

    def get_legal_moves(self, board: Board) -> List[Move]:
        moves: List[Move] = []

        x = self.position.x_position
        y = self.position.y_position

        for dx, dy in self.directions:
            nx, ny = x + dx, y + dy

            while 0 <= nx < 8 and 0 <= ny < 8:
                target = board.positions[nx, ny]

                if target is None:
                    move = Move(self.position, Position(nx, ny))
                    if board.validate_move(move):
                        moves.append(move)
                else:
                    if target.color != self.color:
                        move = Move(self.position, Position(nx, ny))
                        if board.validate_move(move):
                            moves.append(move)
                    break

                nx += dx
                ny += dy

        return moves


class Pawn(Piece):
    def get_legal_moves(self, board: Board) -> List[Move]:
        moves: List[Move] = []

        x = self.position.x_position
        y = self.position.y_position

        direction = -1 if self.color == "black" else 1

        one_step_y = y + direction
        if 0 <= one_step_y < 8 and not board.positions[x, one_step_y]:
            move = Move(self.position, Position(x, one_step_y))
            if board.validate_move(move):
                moves.append(move)

            start_rank = 6 if self.color == "black" else 1
            two_step_y = y + 2 * direction
            if all(
                [
                    y == start_rank,
                    0 <= two_step_y < 8,
                    not board.positions[x, two_step_y],
                ]
            ):
                move2 = Move(self.position, Position(x, two_step_y))
                if board.validate_move(move2):
                    moves.append(move2)

        for dx in (-1, 1):
            nx = x + dx
            ny = y + direction
            if 0 <= nx < 8 and 0 <= ny < 8:
                target = board.positions[nx, ny]
                if target is not None and target.color != self.color:
                    move = Move(self.position, Position(nx, ny))
                    if board.validate_move(move):
                        moves.append(move)

        return moves


class Knight(Piece):
    def get_legal_moves(self, board: Board) -> List[Move]:
        moves: List[Move] = []

        x = self.position.x_position
        y = self.position.y_position

        candidate_offsets = [
            (1, 2),
            (2, 1),
            (-1, 2),
            (-2, 1),
            (1, -2),
            (2, -1),
            (-1, -2),
            (-2, -1),
        ]

        for dx, dy in candidate_offsets:
            nx = x + dx
            ny = y + dy

            if 0 <= nx < 8 and 0 <= ny < 8:
                target = board.positions[nx, ny]

                if target is None or target.color != self.color:
                    move = Move(self.position, Position(nx, ny))
                    if board.validate_move(move):
                        moves.append(move)

        return moves


class Bishop(SlidingPiece):
    @property
    def directions(self) -> List[Tuple[int, int]]:
        return [
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ]


class Rook(SlidingPiece):
    @property
    def directions(self) -> List[Tuple[int, int]]:
        return [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
        ]


class Queen(SlidingPiece):
    @property
    def directions(self) -> List[Tuple[int, int]]:
        return [
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),  # diagonals
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),  # straights
        ]


class King(Piece):
    def get_legal_moves(self, board: Board) -> List[Move]:
        moves: List[Move] = []

        x = self.position.x_position
        y = self.position.y_position

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < 8 and 0 <= ny < 8:
                    target = board.positions[nx, ny]
                    if target is None or target.color != self.color:
                        move = Move(self.position, Position(nx, ny))
                        if board.validate_move(move):
                            moves.append(move)

        moves.extend(self._get_castling_moves(board))

        return moves

    def _get_castling_moves(self, board: Board) -> List[Move]:
        castle_moves: List[Move] = []

        if self.has_moved:
            return castle_moves

        x = self.position.x_position
        y = self.position.y_position

        if board.is_square_attacked(x, y, self.color):
            return castle_moves

        castle_moves += self._castle_side(board, rook_x=7)  # kingside
        castle_moves += self._castle_side(board, rook_x=0)  # queenside

        return castle_moves

    def _castle_side(self, board: Board, rook_x: int) -> List[Move]:
        x = self.position.x_position
        y = self.position.y_position

        rook = board.positions[rook_x, y]
        if not isinstance(rook, Rook):
            return []

        if rook.color != self.color or rook.has_moved:
            return []

        direction = 1 if rook_x > x else -1  # +1 = kingside, -1 = queenside

        cx = x + direction
        while cx != rook_x:
            if board.positions[cx, y] is not None:
                return []
            cx += direction

        dest_x = x + 2 * direction
        path_xs = [x + direction, dest_x]  # the two squares king goes through

        for px in path_xs:
            if board.is_square_attacked(px, y, self.color):
                return []

        # If we get here, castling is allowed
        move = Move(self.position, Position(dest_x, y), is_castling=True)
        # Optional: still run through validate_move for consistency
        if board.validate_move(move):
            return [move]
        return []


class Game:
    def __init__(self):
        self.pieces
        self.history

    def make_move():
        pass

    def get_legal_moves():
        pass

    def get_move_history():
        pass

    def print_board():
        pass
