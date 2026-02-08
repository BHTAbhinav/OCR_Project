from datetime import datetime
from typing import Any, List
import os
import shutil
import uuid

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.api.deps import get_db
from app.models.db import OCRDocument
from app.models.measurement import MeasurementSheetResponse
from app.models.chess import ChessSheetResponse
from app.services.ocr.measurement import MeasurementSheetProcessor
from app.services.ocr.chess import ChessSheetProcessor

router = APIRouter()

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/process/measurement", response_model=MeasurementSheetResponse)
async def process_measurement_sheet(
    file: UploadFile = File(...),
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    """
    Upload and process a Measurement Sheet.
    """
    # 1. Save file
    file_id = str(uuid.uuid4())
    ext = file.filename.split(".")[-1] if "." in file.filename else "jpg"
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.{ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # 2. Process
    try:
        processor = MeasurementSheetProcessor()
        result = processor.process(file_path)
        
        # 3. Save to DB
        doc = OCRDocument(
            filename=file.filename,
            processed_timestamp=datetime.utcnow(),
            status=result.status,
            result=result,
            file_path=file_path,
            content_type=file.content_type
        )
        
        print(f"OCR RESULT BEFORE SAVE: {result.model_dump_json(indent=2)}") # Debug print
        
        # Using model_dump (pydantic v2)
        try:
            await db.measurements.insert_one(doc.model_dump(by_alias=True))
        except Exception as db_e:
            print(f"DATABASE ERROR (Ignored for debugging): {db_e}")
            # We continue so the user gets the JSON result even if DB fails
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/process/chess", response_model=ChessSheetResponse)
async def process_chess_sheet(
    file: UploadFile = File(...),
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    """
    Upload and process a Chess Score Sheet.
    """
    # 1. Save file
    file_id = str(uuid.uuid4())
    ext = file.filename.split(".")[-1] if "." in file.filename else "jpg"
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.{ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # 2. Process
    try:
        processor = ChessSheetProcessor()
        result = processor.process(file_path)
        
        # 3. Save to DB
        doc = OCRDocument(
            filename=file.filename,
            processed_timestamp=datetime.utcnow(),
            status=result.status,
            result=result, # Polymorphic
            file_path=file_path,
            content_type=file.content_type
        )
        await db.chess_games.insert_one(doc.model_dump(by_alias=True))
        
        return result
        
    except Exception as e:
        # Print stack trace in logs if needed
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
