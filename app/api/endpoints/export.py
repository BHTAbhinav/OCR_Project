from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from app.api.deps import get_db
from app.models.db import OCRDocument
from app.models.measurement import MeasurementSheetResponse
from app.models.chess import ChessSheetResponse
from app.services.export.excel import generate_measurement_excel, generate_chess_excel
from app.services.export.pdf import generate_measurement_pdf, generate_chess_pdf

router = APIRouter()

async def get_document(doc_id: str, db: AsyncIOMotorDatabase) -> OCRDocument:
    try:
        doc_data = await db.measurements.find_one({"_id": ObjectId(doc_id)})
        if not doc_data:
            doc_data = await db.chess_games.find_one({"_id": ObjectId(doc_id)})
        
        if not doc_data:
            raise HTTPException(status_code=404, detail="Document not found")
            
        return OCRDocument(**doc_data)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Document ID")

@router.get("/definitions/{doc_id}/excel")
async def export_excel(doc_id: str, db: AsyncIOMotorDatabase = Depends(get_db)):
    doc = await get_document(doc_id, db)
    
    if not doc.result:
        raise HTTPException(status_code=400, detail="Document has no result data")

    # Determine type and generate
    # We parse the result dict back into Pydantic model
    if doc.result.get("type") == "measurement":
        model = MeasurementSheetResponse(**doc.result)
        stream = generate_measurement_excel(model)
        filename = f"{doc.filename}_export.xlsx"
    elif doc.result.get("type") == "chess":
        model = ChessSheetResponse(**doc.result)
        stream = generate_chess_excel(model)
        filename = f"{doc.filename}_export.xlsx"
    else:
        raise HTTPException(status_code=400, detail="Unknown document type")
        
    headers = {
        'Content-Disposition': f'attachment; filename="{filename}"'
    }
    return StreamingResponse(stream, media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', headers=headers)

@router.get("/definitions/{doc_id}/pdf")
async def export_pdf(doc_id: str, db: AsyncIOMotorDatabase = Depends(get_db)):
    doc = await get_document(doc_id, db)
    
    if not doc.result:
        raise HTTPException(status_code=400, detail="Document has no result data")

    if doc.result.get("type") == "measurement":
        model = MeasurementSheetResponse(**doc.result)
        stream = generate_measurement_pdf(model)
        filename = f"{doc.filename}_export.pdf"
    elif doc.result.get("type") == "chess":
        model = ChessSheetResponse(**doc.result)
        stream = generate_chess_pdf(model)
        filename = f"{doc.filename}_export.pdf"
    else:
        raise HTTPException(status_code=400, detail="Unknown document type")
        
    headers = {
        'Content-Disposition': f'attachment; filename="{filename}"'
    }
    return StreamingResponse(stream, media_type='application/pdf', headers=headers)
