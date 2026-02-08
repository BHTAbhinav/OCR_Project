from typing import List, Optional
from pydantic import BaseModel, Field
from app.models.common import Status

class ChessMove(BaseModel):
    move_no: int
    white: str
    black: Optional[str] = None
    white_confidence: float = Field(..., ge=0, le=1)
    black_confidence: float = Field(..., ge=0, le=1)

class InvalidMove(BaseModel):
    move_no: int
    move_text: str
    reason: str

class ChessSheetResponse(BaseModel):
    type: str = "chess"
    status: Status
    moves: List[ChessMove]
    invalid_moves: List[InvalidMove] = []
    pgn: Optional[str] = None
