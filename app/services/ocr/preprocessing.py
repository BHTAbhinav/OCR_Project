import cv2
import numpy as np
from typing import Tuple, List

def load_image(image_path: str) -> np.ndarray:
    return cv2.imread(image_path)

def to_grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

def binarize(image: np.ndarray) -> np.ndarray:
    gray = to_grayscale(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary

def deskew(image: np.ndarray) -> np.ndarray:
    """
    Deskew the image using moments or Hough lines.
    Simple implementation using minAreaRect.
    """
    gray = to_grayscale(image)
    gray = cv2.bitwise_not(gray)
    coords = np.column_stack(np.where(gray > 0))
    angle = cv2.minAreaRect(coords)[-1]
    
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
        
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def detect_table_structure(image: np.ndarray) -> Tuple[List[int], List[int]]:
    """
    Detect horizontal and vertical lines using Morphological Isolation + HoughLinesP.
    """
    gray = to_grayscale(image)
    
    # Resize for consistent processing if image is huge?
    # For now, let's assume standard processing.
    
    # 1. Adaptive Threshold
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
        cv2.THRESH_BINARY_INV, 15, 2
    )
    cv2.imwrite("data/debug/table_binary.png", binary)
    
    # 2. Morphological Isolation
    # Vertical: Erase horizontal stuff, keep vertical structures
    # INCREASED KERNEL: (1, 50). 
    # This removes text strokes (usually < 30px high) but keeps table lines.
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
    v_map = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    # Dilate vertically to bridge gaps
    v_map = cv2.dilate(v_map, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)), iterations=1)
    
    cv2.imwrite("data/debug/debug_v_map.png", v_map)
    
    # Horizontal: Erase vertical stuff, keep horizontal structures
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    h_map = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    # Dilate horizontally
    h_map = cv2.dilate(h_map, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)), iterations=1)
    
    cv2.imwrite("data/debug/debug_h_map.png", h_map)
    
    debug_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    # 3. Hough on Vertical Map
    v_lines_p = cv2.HoughLinesP(
        v_map, 
        rho=1, 
        theta=np.pi/180, 
        threshold=20,       
        minLineLength=100,  # Must be fairly long line (100px)
        maxLineGap=50       # Connect big gaps
    )

    vertical_segments = []
    if v_lines_p is not None:
        for line in v_lines_p:
            x1, y1, x2, y2 = line[0]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            # Strict Verticality
            if dy > 5 * dx: 
                x_center = (x1 + x2) // 2
                vertical_segments.append(x_center)
                cv2.line(debug_img, (x1, y1), (x2, y2), (0, 0, 255), 2) # Red

    # 4. Hough on Horizontal Map
    h_lines_p = cv2.HoughLinesP(
        h_map, 
        rho=1, 
        theta=np.pi/180, 
        threshold=20, 
        minLineLength=100, # At least 100px wide
        maxLineGap=50
    )
    
    horizontal_segments = []
    if h_lines_p is not None:
        for line in h_lines_p:
            x1, y1, x2, y2 = line[0]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dx > 5 * dy:
                y_center = (y1 + y2) // 2
                horizontal_segments.append(y_center)
                cv2.line(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2) # Green

    cv2.imwrite("data/debug/detected_lines.png", debug_img)
            
    # 5. Clustering
    def cluster_coords(coords, threshold=30): # Increased threshold to 30 to merge double lines
        if not coords: return []
        coords.sort()
        groups = []
        current = [coords[0]]
        
        for c in coords[1:]:
            if c - current[-1] < threshold:
                current.append(c)
            else:
                groups.append(int(np.mean(current)))
                current = [c]
        groups.append(int(np.mean(current)))
        return groups
    
    final_h = cluster_coords(horizontal_segments, threshold=30)
    final_v = cluster_coords(vertical_segments, threshold=30)
    
    return final_h, final_v

def split_into_columns(image: np.ndarray, num_columns: int) -> List[np.ndarray]:
    """
    Splits the image into `num_columns` vertical strips.
    """
    h, w = image.shape[:2]
    col_width = w // num_columns
    columns = []
    for i in range(num_columns):
        # simple equal sliding window
        start_x = i * col_width
        end_x = (i + 1) * col_width
        # Add a bit of overlap or margin if needed
        columns.append(image[:, start_x:end_x])
    return columns

def segment_characters(image: np.ndarray) -> List[np.ndarray]:
    """
    Splits a cell image into individual character glyphs using the specified pipeline.
    """
    if image.size == 0:
        return []

    # 1. Preprocessing
    gray = to_grayscale(image)
    
    # Use Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # Adaptive Threshold (Block 11, C 2, INV -> Digits=White, Bg=Black)
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # 2. Remove Table Lines (Crucial step!)
    # Ideally should be done before segmentation passed in, but safeguards here.
    
    h, w = binary.shape
    
    # Remove horizontal lines
    if w > 0:
        h_k_size = max(5, w // 2)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_k_size, 1))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        binary = cv2.subtract(binary, h_lines)
        
    # Remove vertical lines
    if h > 0:
        v_k_size = max(5, h // 2)
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k_size))
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        binary = cv2.subtract(binary, v_lines)
    
    # 3. Morphological Closing (Connect broken strokes)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    
    # 4. Character Candidate Detection
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digit_candidates = []
    
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        
        # Filter noise
        # Area threshold
        if cv2.contourArea(cnt) < 20: continue # Slightly raised
        
        # Height threshold (digit should be significant)
        if ch < 10: continue
        
        # Aspect ration noise (extremely wide lines that were missed?)
        if cw > ch * 4: continue 
        
        digit_candidates.append((x, y, cw, ch))
        
    # 5. Sort Left-to-Right
    digit_candidates.sort(key=lambda b: b[0])
    
    # 6. Extraction & Padding
    glyphs = []
    
    for (x, y, cw, ch) in digit_candidates:
        # Extract
        glyph = binary[y:y+ch, x:x+cw]
        
        # Square Padding
        max_dim = max(cw, ch)
        pad_size = 6 # Add some extra padding
        square_size = max_dim + (pad_size * 2)
        
        square_img = np.zeros((square_size, square_size), dtype=np.uint8)
        
        # Center glyph
        start_x = (square_size - cw) // 2
        start_y = (square_size - ch) // 2
        
        square_img[start_y:start_y+ch, start_x:start_x+cw] = glyph
        
        # 7. Resize to 28x28 (Standard EMNIST)
        resized = cv2.resize(square_img, (28, 28), interpolation=cv2.INTER_AREA)
        
        glyphs.append(resized)
        
    return glyphs
