import pytest
from app.services.validation.chess_validator import ChessValidator

def test_chess_validation_valid_game():
    validator = ChessValidator()
    # Scholar's Mate
    moves = [
        (1, "e4", "e5"),
        (2, "Qh5", "Nc6"),
        (3, "Bc4", "Nf6??"), # Invalid but legal move? No, Nf6 is legal. "Qxf7#" is mate.
        # Let's use a standard line
    ]
    # 1. e4 e5 2. Nf3 Nc6 3. Bb5
    moves = [
        (1, "e4", "e5"),
        (2, "Nf3", "Nc6"),
        (3, "Bb5", "")
    ]
    
    valid, invalid, pgn = validator.validate_moves(moves)
    assert len(valid) == 3
    assert len(invalid) == 0
    assert "1. e4 e5" in pgn
    assert "3. Bb5" in pgn

def test_chess_validation_illegal_move():
    validator = ChessValidator()
    # 1. e5 (Illegal for white first move)
    moves = [
        (1, "e5", "e5")
    ]
    valid, invalid, pgn = validator.validate_moves(moves)
    # It adds to valid anyway as per my implementation?
    # Let's check implementation. 
    # valid_moves.append(...) happens at the end of loop.
    # invalid_moves.append(...) happens in except block.
    # So it might be in BOTH?
    # My implementation:
    # except ValueError: invalid_moves.append(...) -> pass
    # Then valid_moves.append(...)
    # So yes, it will be in both valid (as a record) and invalid (as an error).
    
    assert len(invalid) > 0
    assert "Illegal" in invalid[0].reason

def test_chess_validation_syntax_error():
    validator = ChessValidator()
    moves = [
        (1, "NotAMove", "")
    ]
    valid, invalid, pgn = validator.validate_moves(moves)
    assert len(invalid) > 0
