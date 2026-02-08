from typing import List, Union
from app.models.measurement import MeasurementRecord, MeasurementTotals, AreaSource

TOLERANCE_PERCENT = 0.5  # 0.5%

def to_float(value: Union[str, float, int]) -> float:
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0

def validate_row(record: MeasurementRecord) -> MeasurementRecord:
    """
    Validates a single row based on business rules.
    Rules:
    - Length and Breadth are required.
    - Area = Length * Breadth.
    - If Area is missing (0 or None or empty string), compute it.
    - If Area is present, check tolerance.
    """
    try:
        l = to_float(record.length)
        b = to_float(record.breadth)
        a = to_float(record.area)
        
        computed_area = l * b
        
        # Scenario 1: Area missing or 0
        if a == 0:
            # We set it as string to match the likely desired output format if inputs were strings
            # Or just set as float, pydantic handles it.
            # User sample showed strings. Let's make it robust.
            record.area = computed_area # Pydantic will serialize to number or we can cast to str
            # If we want to force string output: record.area = str(computed_area)
            # But let's leave as float for now, it's safer for type union.
            record.area_source = AreaSource.COMPUTED
            return record

        # Scenario 2: Area present
        diff = abs(a - computed_area)
        tolerance = (TOLERANCE_PERCENT / 100.0) * computed_area
        
        if diff <= tolerance:
            record.area_source = AreaSource.HANDWRITTEN
        else:
            record.flags.append(f"area_mismatch") # User requested specific flag "area_mismatch"
            # We can also add detailed message if helpful, but user showed simple flag.
            # "flags": ["area_mismatch"] in sample.
            # I will strictly add "area_mismatch"
            
    except Exception as e:
        record.flags.append(f"validation_error: {str(e)}")
        
    return record

def calculate_totals(records: List[MeasurementRecord]) -> MeasurementTotals:
    total_area = sum(to_float(r.area) for r in records)
    return MeasurementTotals(sheet_total_area=total_area)
