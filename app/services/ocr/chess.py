import cv2
import numpy as np
from typing import List, Tuple
from app.models.common import Status
from app.models.chess import (
    ChessSheetResponse,
    ChessMove,
    InvalidMove
)
from app.services.ocr.preprocessing import (
    load_image,
    deskew,
    detect_table_structure,
    split_into_columns
)
from app.services.ocr.recognizer import DigitRecognizer, MockDigitRecognizer
from app.services.validation.chess_validator import ChessValidator

class ChessSheetProcessor:
    def __init__(self, recognizer: DigitRecognizer = None):
        self.recognizer = recognizer or MockDigitRecognizer()
        self.validator = ChessValidator()

    def process(self, image_path: str) -> ChessSheetResponse:
        # 1. Load & Preprocess
        raw_image = load_image(image_path)
        if raw_image is None:
            raise ValueError(f"Could not load image at {image_path}")
            
        processed_image = deskew(raw_image)
        
        # 2. Split into 3 columns (Moves 1-20, 21-40, 41-60)
        # We assume the layout is standard FIDE 3-column.
        columns = split_into_columns(processed_image, num_columns=3)
        
        all_raw_moves: List[Tuple[int, str, str]] = []
        
        move_offset = 0
        moves_per_column = 20 # Standard expectation
        
        for col_idx, col_image in enumerate(columns):
            # 3. Row Detection within column
            h_lines, v_lines = detect_table_structure(col_image)
            h_lines.sort()
            v_lines.sort()
            
            # Expecting rows for moves. 
            # We iterate and extract.
            
            row_count = 0
            for i in range(len(h_lines) - 1):
                if row_count >= moves_per_column: break
                
                y1, y2 = h_lines[i], h_lines[i+1]
                if (y2 - y1) < 20: continue # noise
                
                # Assume structure: [MoveNo] [White] [Black] or just [White] [Black] if No is usually pre-printed outside?
                # The reference image has: No | White | Black
                # So we look for 3 vertical cells or 2 if we skip No.
                # Let's try to extract 3 cells if possible, else 2.
                
                cells = []
                
                for j in range(len(v_lines) - 1):
                    x1, x2 = v_lines[j], v_lines[j+1]
                    if (x2 - x1) < 20: continue
                    cells.append(col_image[y1:y2, x1:x2])
                    
                # Mapping logic (Simplified for MVP)
                # If 3 cells: Index, White, Black
                # If 2 cells: White, Black (Index inferred)
                
                white_text = ""
                black_text = ""
                
                current_move_no = move_offset + row_count + 1
                
                if len(cells) >= 3:
                    # cells[0] is index, ignore
                    white_text, _ = self.recognizer.predict(cells[1])
                    black_text, _ = self.recognizer.predict(cells[2])
                elif len(cells) == 2:
                    white_text, _ = self.recognizer.predict(cells[0])
                    black_text, _ = self.recognizer.predict(cells[1])
                else:
                    # Skip or heuristic
                    continue
                
                if white_text or black_text:
                    all_raw_moves.append((current_move_no, white_text, black_text))
                    row_count += 1
            
            move_offset += moves_per_column
            
        # 4. Validation & PGN Generation
        valid_moves, invalid_moves, pgn = self.validator.validate_moves(all_raw_moves)
        
        status = Status.SUCCESS
        if invalid_moves:
            status = Status.PARTIAL
        if not valid_moves and not invalid_moves:
             status = Status.FAILURE

        return ChessSheetResponse(
            status=status,
            moves=valid_moves,
            invalid_moves=invalid_moves,
            pgn=pgn
        )
