import pandas as pd
import io
from app.models.measurement import MeasurementSheetResponse
from app.models.chess import ChessSheetResponse

def generate_measurement_excel(data: MeasurementSheetResponse) -> io.BytesIO:
    # Prepare data for DataFrame
    records = []
    for r in data.records:
        records.append({
            "S.No": r.s_no,
            "Length": r.length,
            "Breadth": r.breadth,
            "Area": r.area,
            "Area Source": r.area_source.value,
            "Flags": ", ".join(r.flags) if r.flags else "OK"
        })
    
    # Create DataFrame
    df = pd.DataFrame(records)
    
    # Add Totals Row
    total_row = {
        "S.No": "TOTAL",
        "Length": "",
        "Breadth": "",
        "Area": data.totals.sheet_total_area,
        "Area Source": "",
        "Validation Errors": ""
    }
    df = pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)

    # Write to Excel
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name="Measurement Sheet")
        
        # Auto-adjust columns width (simplistic)
        worksheet = writer.sheets["Measurement Sheet"]
        for column_cells in worksheet.columns:
            length = max(len(str(cell.value)) for cell in column_cells)
            worksheet.column_dimensions[column_cells[0].column_letter].width = length + 2

    output.seek(0)
    return output

def generate_chess_excel(data: ChessSheetResponse) -> io.BytesIO:
    # Prepare data
    moves = []
    for m in data.moves:
        moves.append({
            "Move No": m.move_no,
            "White": m.white,
            "Black": m.black
        })
    
    df = pd.DataFrame(moves)
    
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name="Chess Score Sheet")
    
    output.seek(0)
    return output
