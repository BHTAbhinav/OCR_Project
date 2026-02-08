from typing import List, Optional, Union
from pydantic import BaseModel, Field
from app.models.common import Status, AreaSource

class MeasurementConfidence(BaseModel):
    length: float = Field(..., ge=0, le=1)
    breadth: float = Field(..., ge=0, le=1)
    area: float = Field(..., ge=0, le=1)

class MeasurementRecord(BaseModel):
    row_id: int
    s_no: Optional[Union[str, int]] = None
    length: Union[str, float, int]
    breadth: Union[str, float, int]
    area: Union[str, float, int]
    area_source: AreaSource
    confidence: MeasurementConfidence
    flags: List[str] = []
    
    # Internal usage, exclude from JSON if user doesn't want it, but useful for debugging?
    # User didn't include it in the sample, but needs_correction is derived from flags.
    # We can exclude it or keep it. Let's keep it but alias/hide if needed.
    # Actually, user said "If locked -> move on".
    # I will keep needs_correction for logic but maybe exclude from export if not needed.
    # For now, I'll rely on flags existence.

class MeasurementTotals(BaseModel):
    sheet_total_area: float

class MeasurementSheetResponse(BaseModel):
    type: str = "measurement"
    status: Status
    records: List[MeasurementRecord]
    totals: MeasurementTotals

