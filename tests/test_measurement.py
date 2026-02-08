import pytest
from app.models.measurement import MeasurementRecord, MeasurementConfidence, AreaSource
from app.services.validation.measurement_validator import validate_row

def test_measurement_validation_valid():
    record = MeasurementRecord(
        row_id=1,
        s_no=1,
        length=10,
        breadth=8,
        area=80,
        area_source=AreaSource.HANDWRITTEN,
        confidence=MeasurementConfidence(length=1.0, breadth=1.0, area=1.0)
    )
    validated = validate_row(record)
    assert not validated.flags
    assert validated.area_source == AreaSource.HANDWRITTEN

def test_measurement_validation_missing_area():
    record = MeasurementRecord(
        row_id=1,
        s_no=1,
        length=10,
        breadth=8,
        area=0,
        area_source=AreaSource.HANDWRITTEN,
        confidence=MeasurementConfidence(length=1.0, breadth=1.0, area=0.0)
    )
    validated = validate_row(record)
    assert validated.area == 80
    assert validated.area_source == AreaSource.COMPUTED
    assert not validated.flags

def test_measurement_validation_incorrect_area():
    record = MeasurementRecord(
        row_id=1,
        s_no=1,
        length=10,
        breadth=8,
        area=100, # Incorrect, should be 80
        area_source=AreaSource.HANDWRITTEN,
        confidence=MeasurementConfidence(length=1.0, breadth=1.0, area=1.0)
    )
    validated = validate_row(record)
    assert validated.flags
    assert "area_mismatch" in validated.flags[0]
