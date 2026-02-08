from fastapi import APIRouter
from app.api.endpoints import ocr, export

api_router = APIRouter()
api_router.include_router(ocr.router, prefix="/ocr", tags=["ocr"])
api_router.include_router(export.router, prefix="/export", tags=["export"])
