"""
Subtable Extraction Module
แปลงจาก table_intersect_human_research.ipynb เป็น module
"""
import cv2
import numpy as np
import io
import time
from PIL import Image
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from pdf2image import convert_from_bytes

try:
    from azure.ai.formrecognizer import DocumentAnalysisClient
    from azure.core.credentials import AzureKeyCredential
    USE_FORM_RECOGNIZER = True
except ImportError:
    USE_FORM_RECOGNIZER = False

from config import (
    AZURE_ENDPOINT, AZURE_KEY,
    DEFAULT_BLOCK_SIZE, DEFAULT_C, DEFAULT_KERNEL_LENGTH,
    DEFAULT_DISTANCE_THRESHOLD, DEFAULT_CORNER_TOLERANCE,
    DEFAULT_TOP_N_FILTER, DEFAULT_DPI
)


@dataclass
class HocrPoint:
    """จุด HOCR (จุดตัดระหว่าง OCR line กับเส้นแนวตั้ง) พร้อม 4 corners"""
    index: int
    line_id: int  # 1 = left, 3 = right
    hocr_y: int  # y coordinate ของจุด HOCR
    text: str  # text จาก OCR
    top_left: Optional[Tuple[int, int]] = None
    top_mid: Optional[Tuple[int, int]] = None
    top_right: Optional[Tuple[int, int]] = None
    bottom_left: Optional[Tuple[int, int]] = None
    bottom_mid: Optional[Tuple[int, int]] = None
    bottom_right: Optional[Tuple[int, int]] = None
    
    def get_bounding_box_corners(self) -> List[Tuple[int, int]]:
        """คืน 4 มุมของกรอบสี่เหลี่ยมตามลำดับ (สำหรับวาดรูป)"""
        if self.line_id == 1:  # ฝั่งซ้าย
            return [self.top_left, self.top_mid, self.bottom_mid, self.bottom_left]
        else:  # ฝั่งขวา (line_id == 3)
            return [self.top_mid, self.top_right, self.bottom_right, self.bottom_mid]
    
    def get_bounding_box_rect(self) -> Optional[Dict[str, int]]:
        """คืนพิกัดกรอบสี่เหลี่ยมในรูปแบบ x, y, width, height"""
        corners = self.get_bounding_box_corners()
        
        if not all(corners):
            return None
        
        x_coords = [c[0] for c in corners]
        y_coords = [c[1] for c in corners]
        
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)
        
        return {
            "x": min_x,
            "y": min_y,
            "width": max_x - min_x,
            "height": max_y - min_y
        }
    
    def to_dict(self) -> Dict:
        """แปลงเป็น dict - คืนพิกัดกรอบสี่เหลี่ยมที่วาดใน final result"""
        corners = self.get_bounding_box_corners()
        bbox_rect = self.get_bounding_box_rect()
        
        result = {
            "index": self.index,
            "line_id": self.line_id,
            "side": "left" if self.line_id == 1 else "right",
            "hocr_y": self.hocr_y,
            "text": self.text,
        }
        
        # เพิ่มพิกัดกรอบสี่เหลี่ยม
        if all(corners):
            result["bounding_box"] = {
                "corners": [
                    {"x": c[0], "y": c[1]} for c in corners
                ],
                "rect": bbox_rect
            }
        else:
            result["bounding_box"] = None
        
        return result



@dataclass
class ExtractionResult:
    """ผลลัพธ์การ extract - คืน HOCR points พร้อม 4 corners แต่ละจุด"""
    success: bool
    page_index: int
    image_size: Dict[str, int]
    hocr_points: List[HocrPoint] = field(default_factory=list)
    debug_images: Dict[str, np.ndarray] = field(default_factory=dict)
    error: Optional[str] = None
    
    def to_dict(self, include_final_image: bool = False) -> Dict:
        result = {
            "success": self.success,
            "page_index": self.page_index,
            "image_size": self.image_size,
            "hocr_points_count": len(self.hocr_points),
            "hocr_points": [h.to_dict() for h in self.hocr_points],
        }
        if self.error:
            result["error"] = self.error
        return result


class SubtableExtractor:
    """Class หลักสำหรับ extract subtables จากภาพ"""
    
    def __init__(
        self,
        azure_endpoint: str = AZURE_ENDPOINT,
        azure_key: str = AZURE_KEY,
        block_size: int = DEFAULT_BLOCK_SIZE,
        c_value: int = DEFAULT_C,
        kernel_length: int = DEFAULT_KERNEL_LENGTH,
        distance_threshold: int = DEFAULT_DISTANCE_THRESHOLD,
        corner_tolerance: int = DEFAULT_CORNER_TOLERANCE,
        top_n_filter: int = DEFAULT_TOP_N_FILTER,
        dpi: int = DEFAULT_DPI,
        # Image enhancement parameters
        brightness: int = 0,
        contrast: float = 1.0,
        gamma: float = 1.0,
        enable_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: tuple = (8, 8),
        enable_hist_eq: bool = False
    ):
        self.azure_endpoint = azure_endpoint
        self.azure_key = azure_key
        self.block_size = block_size
        self.c_value = c_value
        self.kernel_length = kernel_length
        self.distance_threshold = distance_threshold
        self.corner_tolerance = corner_tolerance
        self.top_n_filter = top_n_filter
        self.dpi = dpi
        # Image enhancement settings
        self.brightness = brightness
        self.contrast = contrast
        self.gamma = gamma
        self.enable_clahe = enable_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.enable_hist_eq = enable_hist_eq
        
        # Azure OCR client
        self._ocr_client = None
    
    @property
    def ocr_client(self):
        """Lazy initialization of OCR client"""
        if self._ocr_client is None and USE_FORM_RECOGNIZER:
            self._ocr_client = DocumentAnalysisClient(
                endpoint=self.azure_endpoint,
                credential=AzureKeyCredential(self.azure_key)
            )
        return self._ocr_client
    
    def load_image_from_bytes(self, file_bytes: bytes, filename: str) -> List[np.ndarray]:
        """โหลดภาพจาก bytes - รองรับ PDF และ image"""
        images = []
        
        if filename.lower().endswith('.pdf'):
            # Convert PDF to images
            pil_images = convert_from_bytes(file_bytes, dpi=self.dpi)
            for pil_img in pil_images:
                images.append(np.array(pil_img))
        else:
            # Load image directly
            pil_img = Image.open(io.BytesIO(file_bytes))
            if pil_img.mode != 'RGB':
                pil_img = pil_img.convert('RGB')
            images.append(np.array(pil_img))
        
        return images
    
    def create_line_kernel(self, length: int, angle_degrees: float) -> np.ndarray:
        """สร้าง kernel ที่หมุนไปตามมุมที่กำหนด"""
        kernel = np.zeros((length, length), dtype=np.uint8)
        center = length // 2
        kernel[center, :] = 1
        M = cv2.getRotationMatrix2D((center, center), angle_degrees, 1.0)
        rotated = cv2.warpAffine(kernel, M, (length, length))
        rotated[rotated > 0] = 1
        return rotated.astype(np.uint8)
    
    def enhance_image(self, image_gray: np.ndarray) -> np.ndarray:
        """Apply contrast and brightness enhancements before binarization"""
        enhanced = image_gray.copy()
        
        # Apply brightness/contrast adjustment
        if self.brightness != 0 or self.contrast != 1.0:
            enhanced = cv2.convertScaleAbs(enhanced, 
                                           alpha=self.contrast, 
                                           beta=self.brightness)
        
        # Apply gamma correction
        if self.gamma != 1.0:
            inv_gamma = 1.0 / self.gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 
                             for i in range(256)]).astype("uint8")
            enhanced = cv2.LUT(enhanced, table)
        
        # Apply CLAHE
        if self.enable_clahe:
            clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit,
                                   tileGridSize=self.clahe_tile_grid_size)
            enhanced = clahe.apply(enhanced)
        
        # Apply histogram equalization
        if self.enable_hist_eq:
            enhanced = cv2.equalizeHist(enhanced)
        
        return enhanced
    
    def binarize_image(self, image_np: np.ndarray) -> np.ndarray:
        """Step 2: Binarize image with adaptive threshold"""
        image_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        
        # Apply enhancement before blur
        image_enhanced = self.enhance_image(image_gray)
        
        image_blurred = cv2.GaussianBlur(image_enhanced, (3, 3), 0)
        image_binary = cv2.adaptiveThreshold(
            image_blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=self.block_size,
            C=self.c_value
        )
        return image_binary
    
    def detect_lines(self, image_binary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Step 3: ตรวจจับเส้นแนวนอนและแนวตั้ง"""
        detected_images = {}
        for angle in [0, 90]:
            kernel = self.create_line_kernel(self.kernel_length, angle)
            detected = cv2.morphologyEx(image_binary, cv2.MORPH_OPEN, kernel, iterations=2)
            detected_images[angle] = detected
        
        horizontal = detected_images[0]
        vertical = detected_images[90]
        return horizontal, vertical
    
    def find_intersection_points(
        self, 
        horizontal: np.ndarray, 
        vertical: np.ndarray
    ) -> List[Tuple[int, int]]:
        """Step 4: หาจุดตัดของเส้น"""
        intersections_mask = cv2.bitwise_and(horizontal, vertical)
        
        dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        intersections_mask = cv2.dilate(intersections_mask, dilation_kernel, iterations=1)
        
        contours, _ = cv2.findContours(
            intersections_mask, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        intersection_points = []
        for contour in contours:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                intersection_points.append((cx, cy))
        
        return intersection_points, intersections_mask
    
    def get_ocr_line_data(self, image_np: np.ndarray) -> List[Dict]:
        """Step 5: OCR - หาตำแหน่งข้อความในเอกสาร"""
        if not USE_FORM_RECOGNIZER:
            raise RuntimeError("Azure Form Recognizer not installed. Run: pip install azure-ai-formrecognizer")
        
        # เตรียมภาพ
        pil_img = Image.fromarray(image_np)
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        buf.seek(0)
        
        # เรียก Azure OCR
        poller = self.ocr_client.begin_analyze_document(
            model_id="prebuilt-read",
            document=buf
        )
        results = poller.result()
        
        H, W = image_np.shape[:2]
        line_data = []
        
        for page in results.pages:
            if page.lines:
                for line in page.lines:
                    polygon = line.polygon
                    
                    if page.unit == "pixel":
                        x_coords = [pt.x for pt in polygon]
                        y_coords = [pt.y for pt in polygon]
                    else:
                        scale_x = W / page.width
                        scale_y = H / page.height
                        x_coords = [pt.x * scale_x for pt in polygon]
                        y_coords = [pt.y * scale_y for pt in polygon]
                    
                    x_min = int(min(x_coords))
                    x_max = int(max(x_coords))
                    y_mid = int(np.mean(y_coords))
                    
                    line_data.append({
                        'x_min': x_min,
                        'x_max': x_max,
                        'y': y_mid,
                        'text': line.content
                    })
        
        line_data.sort(key=lambda x: x['y'])
        return line_data, results
    
    def find_hocr_intersections(
        self,
        line_data: List[Dict],
        x_left_mid: int,
        x_right_mid: int
    ) -> Tuple[List[Dict], List[Dict]]:
        """หาจุดตัดระหว่าง OCR lines กับเส้นแนวตั้ง"""
        intersections_line1 = []
        intersections_line3 = []
        
        for line_info in line_data:
            y_mid = line_info['y']
            x_line_min = line_info['x_min']
            x_line_max = line_info['x_max']
            center_x = (x_line_min + x_line_max) / 2
            
            distance_to_line1 = abs(center_x - x_left_mid)
            if distance_to_line1 <= self.distance_threshold:
                intersections_line1.append({
                    'point': (x_left_mid, y_mid),
                    'center': (int(center_x), y_mid),
                    'distance': distance_to_line1,
                    'text': line_info['text'],
                    'line_id': 1
                })
            
            distance_to_line3 = abs(center_x - x_right_mid)
            if distance_to_line3 <= self.distance_threshold:
                intersections_line3.append({
                    'point': (x_right_mid, y_mid),
                    'center': (int(center_x), y_mid),
                    'distance': distance_to_line3,
                    'text': line_info['text'],
                    'line_id': 3
                })
        
        return intersections_line1, intersections_line3
    
    def filter_top_n_points(
        self, 
        intersections: List[Dict],
        top_n: int = None
    ) -> List[Dict]:
        """กรอง N จุดบนสุดให้เหลือจุดเดียว"""
        if top_n is None:
            top_n = self.top_n_filter
            
        # เรียงตาม y (บนลงล่าง)
        sorted_intersections = sorted(intersections, key=lambda x: x['point'][1])
        
        if len(sorted_intersections) > top_n:
            # จาก N จุดบนสุด ให้แสดงเฉพาะจุดบนสุด (จุดแรก)
            # จุดที่ N+1 เป็นต้นไป แสดงปกติ
            return [sorted_intersections[0]] + sorted_intersections[top_n:]
        else:
            # ถ้ามีน้อยกว่า N+1 จุด ให้แสดงเฉพาะจุดบนสุด
            return [sorted_intersections[0]] if len(sorted_intersections) > 0 else []
    
    def find_nearest_corner_above(
        self,
        hocr_y: int,
        target_x: int,
        intersection_points: List[Tuple[int, int]]
    ) -> Optional[Tuple[int, int]]:
        """หา corner point ที่ใกล้ target_x และอยู่เหนือ hocr_y"""
        candidates = []
        for cx, cy in intersection_points:
            if cy < hocr_y and abs(cx - target_x) <= self.corner_tolerance:
                candidates.append((cx, cy))
        
        if candidates:
            return min(candidates, key=lambda p: abs(p[1] - hocr_y))
        return None
    
    def find_bottommost_corner(
        self,
        target_x: int,
        intersection_points: List[Tuple[int, int]]
    ) -> Optional[Tuple[int, int]]:
        """หา corner point ที่อยู่ล่างสุดของตาราง"""
        candidates = []
        for cx, cy in intersection_points:
            if abs(cx - target_x) <= self.corner_tolerance:
                candidates.append((cx, cy))
        
        if candidates:
            return max(candidates, key=lambda p: p[1])
        return None
    
    def build_hocr_points(
        self,
        intersections_display: List[Dict],
        intersection_points: List[Tuple[int, int]],
        x_min: int,
        x_mid: int,
        x_max: int,
        line_id: int
    ) -> List[HocrPoint]:
        """สร้าง HOCR points พร้อม 4 corners ของแต่ละจุด"""
        hocr_points = []
        
        if len(intersections_display) == 0:
            return hocr_points
        
        # หา HOCR ล่างสุด
        hocr_bottom = max(intersections_display, key=lambda x: x['point'][1])
        hocr_bottom_y = hocr_bottom['point'][1]
        
        for idx, hocr in enumerate(intersections_display):
            hocr_x, hocr_y = hocr['point']
            is_bottom = (hocr == hocr_bottom)
            
            point = HocrPoint(
                index=idx,
                line_id=line_id,
                hocr_y=hocr_y,
                text=hocr['text']
            )
            
            if line_id == 1:  # ฝั่งซ้าย - หา 4 corners: top_left, top_mid, bottom_left, bottom_mid
                point.top_left = self.find_nearest_corner_above(hocr_y, x_min, intersection_points)
                point.top_mid = self.find_nearest_corner_above(hocr_y, x_mid, intersection_points)
                
                if is_bottom:
                    point.bottom_left = self.find_bottommost_corner(x_min, intersection_points)
                    point.bottom_mid = self.find_bottommost_corner(x_mid, intersection_points)
                else:
                    point.bottom_left = self.find_nearest_corner_above(hocr_bottom_y, x_min, intersection_points)
                    point.bottom_mid = self.find_nearest_corner_above(hocr_bottom_y, x_mid, intersection_points)
            
            else:  # ฝั่งขวา (line_id == 3) - หา 4 corners: top_mid, top_right, bottom_mid, bottom_right
                point.top_mid = self.find_nearest_corner_above(hocr_y, x_mid, intersection_points)
                point.top_right = self.find_nearest_corner_above(hocr_y, x_max, intersection_points)
                
                if is_bottom:
                    point.bottom_mid = self.find_bottommost_corner(x_mid, intersection_points)
                    point.bottom_right = self.find_bottommost_corner(x_max, intersection_points)
                else:
                    point.bottom_mid = self.find_nearest_corner_above(hocr_bottom_y, x_mid, intersection_points)
                    point.bottom_right = self.find_nearest_corner_above(hocr_bottom_y, x_max, intersection_points)
            
            hocr_points.append(point)
        
        return hocr_points
    
    def draw_debug_image(
        self,
        image_np: np.ndarray,
        intersection_points: List[Tuple[int, int]],
        line_data: List[Dict],
        x_min: int,
        x_mid: int,
        x_max: int,
        x_left_mid: int,
        x_right_mid: int,
        hocr_points: List[HocrPoint]
    ) -> np.ndarray:
        """วาดภาพ debug แสดงผลลัพธ์สุดท้าย"""
        H, W = image_np.shape[:2]
        result = image_np.copy()
        
        # วาดจุดตัดมุมตารางทั้งหมด
        for point in intersection_points:
            cv2.circle(result, point, 6, (255, 200, 0), -1)
        
        # วาดเส้นแนวนอนจาก OCR
        for line_info in line_data:
            y_mid = line_info['y']
            x_min_line = line_info['x_min']
            x_max_line = line_info['x_max']
            center_x = int((x_min_line + x_max_line) / 2)
            
            cv2.line(result, (x_min_line, y_mid), (x_max_line, y_mid), (255, 150, 150), 1)
            cv2.circle(result, (center_x, y_mid), 3, (128, 128, 128), -1)
        
        # วาดเส้นแนวตั้ง
        cv2.line(result, (x_left_mid, 0), (x_left_mid, H), (0, 180, 0), 4)
        cv2.line(result, (x_mid, 0), (x_mid, H), (180, 180, 180), 2)
        cv2.line(result, (x_right_mid, 0), (x_right_mid, H), (255, 0, 255), 4)
        
        # สร้าง colormap
        import matplotlib.pyplot as plt
        colors = plt.cm.get_cmap('hsv', len(hocr_points) + 2)
        
        # วาด HOCR points
        for idx, point in enumerate(hocr_points):
            color_rgb = colors(idx)[:3]
            box_color = tuple((np.array(color_rgb) * 255).astype(int).tolist())
            
            if point.line_id == 1:
                corners = [point.top_left, point.top_mid, point.bottom_mid, point.bottom_left]
            else:
                corners = [point.top_mid, point.top_right, point.bottom_right, point.bottom_mid]
            
            if all(corners):
                pts = np.array(corners, np.int32)
                cv2.polylines(result, [pts], True, box_color, 4)
                
                for pt in corners:
                    cv2.circle(result, pt, 8, (255, 255, 0), -1)
                    cv2.circle(result, pt, 10, (0, 0, 0), 2)
        
        return result
    
    def extract(
        self,
        file_bytes: bytes,
        filename: str,
        include_debug: bool = False,
        top_n_filter: int = None
    ) -> List[ExtractionResult]:
        """
        Main extraction method
        
        Args:
            file_bytes: ไฟล์ PDF หรือ image ในรูปแบบ bytes
            filename: ชื่อไฟล์ (ใช้ตรวจสอบ extension)
            include_debug: รวมภาพ debug หรือไม่
            top_n_filter: จำนวนจุดบนสุดที่จะรวมเป็นจุดเดียว (override default)
            
        Returns:
            List[ExtractionResult] - ผลลัพธ์สำหรับแต่ละหน้า
        """
        if top_n_filter is None:
            top_n_filter = self.top_n_filter
        
        results = []
        
        try:
            # Load images
            print(f"📁 Loading images from {filename}...")
            start_time = time.time()
            images = self.load_image_from_bytes(file_bytes, filename)
            load_time = time.time() - start_time
            print(f"✓ Load images: {load_time:.2f}s")
            
            for page_idx, image_np in enumerate(images):
                try:
                    page_start = time.time()
                    print(f"\n📄 Processing Page {page_idx + 1}/{len(images)}...")
                    
                    H, W = image_np.shape[:2]
                    debug_images = {}
                    
                    # Step 1: Original image
                    if include_debug:
                        debug_images['step1_original'] = image_np.copy()
                    
                    # Step 2: Binarize
                    step_start = time.time()
                    image_binary = self.binarize_image(image_np)
                    step_time = time.time() - step_start
                    print(f"  Step 2 - Binarize: {step_time:.2f}s")
                    if include_debug:
                        debug_images['step2_binary'] = image_binary.copy()
                    
                    # Step 3: Detect lines
                    step_start = time.time()
                    horizontal, vertical = self.detect_lines(image_binary)
                    step_time = time.time() - step_start
                    print(f"  Step 3 - Detect lines: {step_time:.2f}s")
                    if include_debug:
                        debug_images['step3_horizontal'] = horizontal.copy()
                        debug_images['step3_vertical'] = vertical.copy()
                    
                    # Step 4: Find intersections
                    step_start = time.time()
                    intersection_points, intersections_mask = self.find_intersection_points(
                        horizontal, vertical
                    )
                    step_time = time.time() - step_start
                    print(f"  Step 4 - Find intersections: {step_time:.2f}s ({len(intersection_points)} points)")
                    if include_debug:
                        debug_images['step4_intersections'] = intersections_mask.copy()
                    
                    if len(intersection_points) == 0:
                        results.append(ExtractionResult(
                            success=False,
                            page_index=page_idx,
                            image_size={"width": W, "height": H},
                            error="No intersection points found"
                        ))
                        continue
                    
                    # Calculate division lines
                    x_coords = [p[0] for p in intersection_points]
                    y_coords = [p[1] for p in intersection_points]
                    
                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)
                    
                    x_mid = (x_min + x_max) // 2
                    x_left_mid = (x_min + x_mid) // 2
                    x_right_mid = (x_mid + x_max) // 2
                    
                    # Step 5: OCR
                    step_start = time.time()
                    line_data, ocr_results = self.get_ocr_line_data(image_np)
                    step_time = time.time() - step_start
                    print(f"  Step 5 - OCR: {step_time:.2f}s ({len(line_data)} lines detected)")
                    if include_debug:
                        # Draw OCR results
                        ocr_image = image_np.copy()
                        for line_info in line_data:
                            y_mid = line_info['y']
                            cv2.line(ocr_image, (line_info['x_min'], y_mid), 
                                    (line_info['x_max'], y_mid), (255, 0, 0), 3)
                        debug_images['step5_ocr'] = ocr_image
                    
                    # Step 6: Find HOCR intersections
                    step_start = time.time()
                    intersections_line1, intersections_line3 = self.find_hocr_intersections(
                        line_data, x_left_mid, x_right_mid
                    )
                    step_time = time.time() - step_start
                    print(f"  Step 6 - Find HOCR intersections: {step_time:.2f}s")
                    
                    # Step 7: Filter top N points
                    step_start = time.time()
                    intersections_line1_display = self.filter_top_n_points(
                        intersections_line1, top_n_filter
                    )
                    intersections_line3_display = self.filter_top_n_points(
                        intersections_line3, top_n_filter
                    )
                    step_time = time.time() - step_start
                    print(f"  Step 7 - Filter top N points: {step_time:.2f}s")
                    
                    # Step 8: Build HOCR points with 4 corners
                    step_start = time.time()
                    hocr_points = []
                    
                    points_line1 = self.build_hocr_points(
                        intersections_line1_display,
                        intersection_points,
                        x_min, x_mid, x_max,
                        line_id=1
                    )
                    hocr_points.extend(points_line1)
                    
                    points_line3 = self.build_hocr_points(
                        intersections_line3_display,
                        intersection_points,
                        x_min, x_mid, x_max,
                        line_id=3
                    )
                    hocr_points.extend(points_line3)
                    step_time = time.time() - step_start
                    print(f"  Step 8 - Build HOCR points: {step_time:.2f}s ({len(hocr_points)} points)")
                    
                    if include_debug:
                        # Draw final result
                        step_start = time.time()
                        final_image = self.draw_debug_image(
                            image_np,
                            intersection_points,
                            line_data,
                            x_min, x_mid, x_max,
                            x_left_mid, x_right_mid,
                            hocr_points
                        )
                        step_time = time.time() - step_start
                        print(f"  Step 9 - Draw final image: {step_time:.2f}s")
                        debug_images['step6_final'] = final_image
                    
                    page_total_time = time.time() - page_start
                    print(f"✓ Page {page_idx + 1} completed in {page_total_time:.2f}s")
                    
                    results.append(ExtractionResult(
                        success=True,
                        page_index=page_idx,
                        image_size={"width": W, "height": H},
                        hocr_points=hocr_points,
                        debug_images=debug_images if include_debug else {}
                    ))
                    
                except Exception as e:
                    print(f"✗ Page {page_idx + 1} failed: {str(e)}")
                    results.append(ExtractionResult(
                        success=False,
                        page_index=page_idx,
                        image_size={"width": W, "height": H},
                        error=str(e)
                    ))
        
        except Exception as e:
            print(f"✗ Extraction failed: {str(e)}")
            results.append(ExtractionResult(
                success=False,
                page_index=0,
                image_size={"width": 0, "height": 0},
                error=str(e)
            ))
        
        return results
