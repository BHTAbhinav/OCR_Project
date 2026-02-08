import cv2
import numpy as np
import pytesseract
from typing import List, Tuple, Dict, Optional
from app.models.common import Status, AreaSource
from app.models.measurement import (
    MeasurementSheetResponse, 
    MeasurementRecord, 
    MeasurementConfidence, 
    MeasurementTotals
)
from app.services.ocr.preprocessing import (
    load_image, 
    deskew, 
    detect_table_structure
)
from app.services.validation.measurement_validator import validate_row, calculate_totals

class measurement_column:
    def __init__(self, index: int, x1: int, x2: int):
        self.index = index
        self.x1 = x1
        self.x2 = x2
        self.width = x2 - x1
        self.values: Dict[int, str] = {} # row_index -> value
        self.confidences: Dict[int, float] = {} # row_index -> conf
        self.non_empty_count = 0

    def add_value(self, row_idx: int, value: str, conf: float):
        self.values[row_idx] = value
        self.confidences[row_idx] = conf
        if value.strip():
            self.non_empty_count += 1

class MeasurementSheetProcessor:
    def __init__(self):
        pass

    def preprocess_cell(self, img: np.ndarray) -> np.ndarray:
        # 1. Grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
            
        # 2. Upscale (2x) 
        scaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
        
        # 3. Adaptive Threshold (Better for handwriting/shadows than Otsu)
        # Block size 21, C=10 (filters bg noise)
        binary = cv2.adaptiveThreshold(
            scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 21, 10
        )
        
        # Invert so text is White, BG is Black for morphology
        binary = cv2.bitwise_not(binary)
        
        # 4. Clean Borders (Remove lines touching edges)
        h, w = binary.shape
        margin = 3
        binary[:margin, :] = 0
        binary[-margin:, :] = 0
        binary[:, :margin] = 0
        binary[:, -margin:] = 0
        
        # 5. Dilation (Thicken strokes)
        # Handwritten digits can be thin. result is better for Tesseract.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        
        # 6. Centering & Padding
        # Find coords of text
        coords = cv2.findNonZero(dilated)
        
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            
            # Filter noise (tiny dots)
            if w < 5 or h < 5: 
                 return np.full((50, 50), 255, dtype=np.uint8)

            # Extract roi
            roi = dilated[y:y+h, x:x+w]
            
            # Invert back to Black Text on White BG for Tesseract
            roi = cv2.bitwise_not(roi)
            
            # Pad
            pad = 20
            h_new, w_new = h + 2*pad, w + 2*pad
            centered = np.full((h_new, w_new), 255, dtype=np.uint8)
            centered[pad:pad+h, pad:pad+w] = roi
            
            return centered
        else:
            return np.full((50, 50), 255, dtype=np.uint8)

    def process(self, image_path: str) -> MeasurementSheetResponse:
        # 1. Load & Preprocess
        raw_image = load_image(image_path)
        if raw_image is None:
            raise ValueError(f"Could not load image at {image_path}")
            
        processed_image = deskew(raw_image)
        
        # 2. Table Structure
        h_lines, v_lines = detect_table_structure(processed_image)
        
        print(f"[DEBUG] Structure: Found {len(h_lines)} h-lines, {len(v_lines)} v-lines.")
        h_lines.sort()
        v_lines.sort()
        
        # 3. Identify Potential Columns first
        columns: List[measurement_column] = []
        for j in range(len(v_lines) - 1):
            x1, x2 = v_lines[j], v_lines[j+1]
            if (x2 - x1) < 50: # Increased from 20 to 50 to filter split-digit columns
                 continue 
            columns.append(measurement_column(len(columns), x1, x2))

        print(f"[DEBUG] Identified {len(columns)} potential columns.")
        
        # 4. Extract Data (Iterate Rows)
        row_indices = []
        
        for i in range(len(h_lines) - 1):
            y1, y2 = h_lines[i], h_lines[i+1]
            height = y2 - y1
            if height < 20: continue 

            # Skip Header Check (Row 0 is usually header)
            if i == 0:
                print(f"[DEBUG] Skipping header row {i}")
                continue
                
            row_indices.append(i) # Keep track of valid data rows
            
            for col in columns:
                # --- INNER CROP ---
                # Add margin to avoid capturing the grid lines themselves
                margin = 4
                
                # Ensure we don't crop out of bounds or invert
                cy1 = min(y1 + margin, y2 - 1)
                cy2 = max(y1 + 1, y2 - margin)
                cx1 = min(col.x1 + margin, col.x2 - 1)
                cx2 = max(col.x1 + 1, col.x2 - margin)
                
                # Check for degenerate cells
                if (cy2 - cy1) < 5 or (cx2 - cx1) < 5:
                    col.add_value(i, "", 0.0)
                    continue

                # Get raw cell
                cell_raw = processed_image[cy1:cy2, cx1:cx2]
                
                # Preprocess for OCR
                cell_ocr = self.preprocess_cell(cell_raw)
                
                # Debug save
                debug_path = f"data/debug/cells/r{i}_c{col.index}.png"
                cv2.imwrite(debug_path, cell_ocr)
                
                # OCR
                # PSM 6: Assume a single uniform block of text. 
                custom_config = r'--psm 6 --oem 3 -c tessedit_char_whitelist=0123456789'
                val = pytesseract.image_to_string(cell_ocr, config=custom_config)
                val = val.strip()
                conf = 1.0 if val else 0.0
                
                # print(f"[DEBUG] R{i} C{col.index}: '{val}'")
                col.add_value(i, val, conf)
                
        # 5. Prune Columns
        valid_columns = []
        for col in columns:
            fill_ratio = col.non_empty_count / len(row_indices) if row_indices else 0
            print(f"[DEBUG] Col {col.index} (w={col.width}): {col.non_empty_count}/{len(row_indices)} non-empty. Values: {list(col.values.values())[:3]}")
            
            # Threshold: Keep if > 10% filled
            if fill_ratio > 0.1: 
                valid_columns.append(col)
        
        print(f"[DEBUG] Pruned to {len(valid_columns)} valid columns.")
        
        # 6. Map to Schema (S.No, Len, Bre, Area)
        records: List[MeasurementRecord] = []
        
        if len(valid_columns) < 4:
            print("[WARNING] Found fewer than 4 valid columns. Mapping might be partial.")
            
        for i in row_indices:
            try:
                # Default values
                vals = {
                    's_no': 0, 'len': "0", 'bre': "0", 'area': "0",
                    'len_c': 0.0, 'bre_c': 0.0, 'area_c': 0.0
                }
                
                # Map available columns
                if len(valid_columns) > 0:
                    v = valid_columns[0].values.get(i, "")
                    try: vals['s_no'] = int(v)
                    except: vals['s_no'] = 0
                    
                if len(valid_columns) > 1:
                    vals['len'] = valid_columns[1].values.get(i, "0") or "0"
                    vals['len_c'] = valid_columns[1].confidences.get(i, 0.0)
                    
                if len(valid_columns) > 2:
                    vals['bre'] = valid_columns[2].values.get(i, "0") or "0"
                    vals['bre_c'] = valid_columns[2].confidences.get(i, 0.0)
                    
                if len(valid_columns) > 3:
                     vals['area'] = valid_columns[3].values.get(i, "0") or "0"
                     vals['area_c'] = valid_columns[3].confidences.get(i, 0.0)

                # Skip empty rows (all zeroes)
                if vals['len'] == "0" and vals['bre'] == "0" and vals['area'] == "0":
                    continue

                record = MeasurementRecord(
                    row_id=i+1,
                    s_no=vals['s_no'],
                    length=vals['len'],
                    breadth=vals['bre'],
                    area=vals['area'],
                    area_source=AreaSource.HANDWRITTEN,
                    confidence=MeasurementConfidence(
                        length=vals['len_c'], 
                        breadth=vals['bre_c'], 
                        area=vals['area_c']
                    )
                )
                
                validated_record = validate_row(record)
                records.append(validated_record)
                
            except Exception as e:
                print(f"Error constructing record for row {i}: {e}")
                continue

        totals = calculate_totals(records)
        
        status = Status.SUCCESS
        if any(r.flags for r in records): status = Status.PARTIAL
        if not records: status = Status.FAILURE

        return MeasurementSheetResponse(
            status=status,
            records=records,
            totals=totals
        )
