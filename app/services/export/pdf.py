import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from app.models.measurement import MeasurementSheetResponse
from app.models.chess import ChessSheetResponse

def generate_measurement_pdf(data: MeasurementSheetResponse) -> io.BytesIO:
    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=letter)
    elements = []
    styles = getSampleStyleSheet()

    # Title
    elements.append(Paragraph("Measurement Sheet Report", styles['Title']))
    elements.append(Spacer(1, 12))

    # Table Data
    table_data = [["S.No", "Length", "Breadth", "Area", "Source", "Validation"]]
    for r in data.records:
        error_text = "OK"
        if r.flags:
            error_text = "FLAG" # Shorten for PDF
        table_data.append([
            str(r.s_no or ""),
            str(r.length),
            str(r.breadth),
            str(r.area),
            r.area_source.value[:4], # Shorten
            error_text
        ])
    
    # Total
    table_data.append(["TOTAL", "", "", str(data.totals.sheet_total_area), "", ""])

    # Table Style
    t = Table(table_data)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(t)
    doc.build(elements)
    output.seek(0)
    return output

def generate_chess_pdf(data: ChessSheetResponse) -> io.BytesIO:
    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=letter)
    elements = []
    styles = getSampleStyleSheet()

    # Title
    elements.append(Paragraph("Chess Score Sheet Report", styles['Title']))
    elements.append(Spacer(1, 12))

    # PGN
    if data.pgn:
        elements.append(Paragraph("PGN:", styles['Heading2']))
        elements.append(Paragraph(data.pgn, styles['BodyText']))
        elements.append(Spacer(1, 12))

    # Table Data
    table_data = [["Move", "White", "Black"]]
    for m in data.moves:
        table_data.append([
            str(m.move_no),
            m.white,
            m.black or ""
        ])
    
    t = Table(table_data)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(t)
    doc.build(elements)
    output.seek(0)
    return output
