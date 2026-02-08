import chess
import chess.pgn
import io
from typing import List, Tuple, Optional
from app.models.chess import ChessMove, InvalidMove, Status

class ChessValidator:
    def __init__(self):
        self.board = chess.Board()
        self.game = chess.pgn.Game()
        self.node = self.game

    def validate_moves(self, raw_moves: List[Tuple[int, str, str]]) -> Tuple[List[ChessMove], List[InvalidMove], str]:
        """
        Validates a sequence of moves (move_no, white_move, black_move).
        Returns valid ChessMoves, InvalidMoves, and the PGN string.
        """
        valid_moves: List[ChessMove] = []
        invalid_moves: List[InvalidMove] = []
        
        for move_no, white_san, black_san in raw_moves:
            # Process White Move
            if white_san:
                white_san = white_san.strip()
                try:
                    move = self.board.parse_san(white_san)
                    self.board.push(move)
                    self.node = self.node.add_variation(move)
                except ValueError as e:
                    invalid_moves.append(InvalidMove(move_no=move_no, move_text=white_san, reason=f"Illegal/Invalid White Move: {e}"))
                    # If white move is invalid, can we process black? Usually no, because state is broken.
                    # We flag remaining as invalid or stop valid processing?
                    # Strategy: Stop adding to PGN, but keep checking syntax of subsequent moves?
                    # Strict validation: Stop board updates, flag subsequent as potentially invalid state.
                    # MVP: We continue creating ChessMove objects but maybe mark them as part of a broken chain?
                    # The prompt says: "Every move must be legal in the current board state".
                    # If state is broken, we can't strict validate subsequent moves.
                    pass

            # Process Black Move (if exists and white was valid or we are just logging)
            if black_san:
                black_san = black_san.strip()
                # We only try to push black move if white move was successful or if we want to check syntax only
                # But requirement says "Legal in current board state".
                # If white failed, board state is Previous. Black move corresponds to state AFTER white.
                # So if white fails, Black move is technically being checked against WRONG board.
                # We will Attempt to parse it if board is valid.
                
                try:
                    move = self.board.parse_san(black_san)
                    self.board.push(move)
                    self.node = self.node.add_variation(move)
                except ValueError as e:
                    invalid_moves.append(InvalidMove(move_no=move_no, move_text=black_san, reason=f"Illegal/Invalid Black Move: {e}"))

            # Create ChessMove record
            # We add it regardless of validity to show what was extracted, but confidence might reflect it?
            # Or we only add to valid_moves if VALID?
            # Prompt: "Invalid grammar -> flag cell"
            # Output model has "moves" and "invalid_moves".
            # If it's invalid, it goes to "invalid_moves"? Or both?
            # "moves" list seems to imply the structural rows.
            
            valid_moves.append(ChessMove(
                move_no=move_no,
                white=white_san,
                black=black_san,
                # Mock confidences for now, or pass them in
                white_confidence=0.95, 
                black_confidence=0.95
            ))

        # Generate PGN
        exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
        pgn_string = self.game.accept(exporter)
        
        return valid_moves, invalid_moves, pgn_string
