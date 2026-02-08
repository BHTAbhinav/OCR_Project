from datetime import datetime
from typing import Optional, Union, Any, Dict
from pydantic import BaseModel, Field
from app.models.measurement import MeasurementSheetResponse
from app.models.chess import ChessSheetResponse

class OCRDocument(BaseModel):
    id: Optional[str] = Field(None, alias="_id")
    filename: str
    upload_timestamp: datetime = Field(default_factory=datetime.utcnow)
    processed_timestamp: Optional[datetime] = None
    status: str = "pending"  # pending, processing, completed, failed
    
    # Polymorphic field for the result
    result: Optional[Union[MeasurementSheetResponse, ChessSheetResponse, Dict[str, Any]]] = None
    
    # Metadata
    file_path: str
    content_type: str

    class Config:
        populate_by_name = True
        json_encoders = {datetime: lambda v: v.isoformat()}
