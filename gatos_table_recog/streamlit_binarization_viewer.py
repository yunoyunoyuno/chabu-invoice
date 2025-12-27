"""
Streamlit App for PDF Binarization Parameter Tuning
แสดง preview original และ binarized image พร้อมปรับ parameters
เมื่อ submit แล้วจะส่งไปยัง API และแสดงผล .png เหมือน test_api.py
"""
import streamlit as st
import requests
import json
import cv2
import numpy as np
from PIL import Image
from pdf2image import convert_from_bytes
import io
from pathlib import Path
import zipfile
import tempfile

# Configuration
API_URL = "http://localhost:8001/extract_subtables"
DEBUG_API_URL = "http://localhost:8001/debug"
DEFAULT_DPI = 200


def load_pdf_images(pdf_bytes: bytes, dpi: int = DEFAULT_DPI):
    """แปลง PDF เป็น list of images"""
    try:
        pil_images = convert_from_bytes(pdf_bytes, dpi=dpi)
        images = [np.array(img) for img in pil_images]
        return images
    except Exception as e:
        st.error(f"Error loading PDF: {e}")
        return []


def load_image_file(file_bytes: bytes):
    """โหลดไฟล์ภาพ"""
    try:
        pil_img = Image.open(io.BytesIO(file_bytes))
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        return [np.array(pil_img)]
    except Exception as e:
        st.error(f"Error loading image: {e}")
        return []


def enhance_image(image_gray: np.ndarray, brightness: int, contrast: float, 
                  gamma: float, enable_clahe: bool, clahe_clip_limit: float, 
                  enable_hist_eq: bool) -> np.ndarray:
    """Apply image enhancement (same as SubtableExtractor)"""
    enhanced = image_gray.copy()
    
    # Apply brightness/contrast adjustment
    if brightness != 0 or contrast != 1.0:
        enhanced = cv2.convertScaleAbs(enhanced, alpha=contrast, beta=brightness)
    
    # Apply gamma correction
    if gamma != 1.0:
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 
                         for i in range(256)]).astype("uint8")
        enhanced = cv2.LUT(enhanced, table)
    
    # Apply CLAHE
    if enable_clahe:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply(enhanced)
    
    # Apply histogram equalization
    if enable_hist_eq:
        enhanced = cv2.equalizeHist(enhanced)
    
    return enhanced


def binarize_image_preview(image_np: np.ndarray, block_size: int, c_value: int,
                           brightness: int, contrast: float, gamma: float,
                           enable_clahe: bool, clahe_clip_limit: float,
                           enable_hist_eq: bool) -> np.ndarray:
    """Binarize image locally for preview (same as SubtableExtractor)"""
    # Convert to grayscale
    image_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    
    # Apply enhancement
    image_enhanced = enhance_image(image_gray, brightness, contrast, gamma, 
                                   enable_clahe, clahe_clip_limit, enable_hist_eq)
    
    # Gaussian blur
    image_blurred = cv2.GaussianBlur(image_enhanced, (3, 3), 0)
    
    # Adaptive threshold
    image_binary = cv2.adaptiveThreshold(
        image_blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block_size,
        C=c_value
    )
    
    return image_binary


def send_to_api(file_bytes: bytes, filename: str, params: dict, include_final_image: bool = True):
    """ส่งไฟล์ไปยัง API พร้อม parameters"""
    try:
        files = {'file': (filename, file_bytes, 'application/pdf' if filename.endswith('.pdf') else 'image/png')}
        data = {
            'top_n_filter': params['top_n_filter'],
            'distance_threshold': params['distance_threshold'],
            'block_size': params['block_size'],
            'c_value': params['c_value'],
            'brightness': params['brightness'],
            'contrast': params['contrast'],
            'gamma': params['gamma'],
            'enable_clahe': params['enable_clahe'],
            'clahe_clip_limit': params['clahe_clip_limit'],
            'enable_hist_eq': params['enable_hist_eq'],
            'include_final_image': include_final_image
        }
        
        with st.spinner('🚀 Sending to API...'):
            response = requests.post(API_URL, files=files, data=data)
        
        if response.status_code == 200:
            if include_final_image and response.headers.get('content-type') == 'application/zip':
                return {'type': 'zip', 'content': response.content}
            else:
                return {'type': 'json', 'content': response.json()}
        else:
            st.error(f"❌ API Error: {response.status_code}")
            st.text(response.text)
            return None
    except Exception as e:
        st.error(f"❌ Request failed: {e}")
        return None


def draw_bounding_boxes(image_np: np.ndarray, hocr_points: list) -> np.ndarray:
    """วาด bounding boxes บนภาพ (เหมือน test_api.py)"""
    result_image = image_np.copy()
    
    for hocr in hocr_points:
        side = hocr.get('side', 'unknown')
        bbox = hocr.get('bounding_box')
        
        if bbox:
            rect = bbox['rect']
            x, y, w, h = rect['x'], rect['y'], rect['width'], rect['height']
            
            # เลือกสีตาม side
            if side == 'left':
                color = (255, 0, 0)  # Red for left
                thickness = 3
            elif side == 'right':
                color = (0, 0, 255)  # Blue for right
                thickness = 3
            else:
                color = (0, 255, 0)  # Green for others
                thickness = 2
            
            # วาด rectangle
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, thickness)
            
            # วาด label
            label = f"{side.upper()}-{hocr['index']+1}"
            cv2.putText(result_image, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return result_image


def main():
    st.set_page_config(page_title="PDF Binarization Viewer", layout="wide")
    
    st.title("📄 PDF Binarization Parameter Tuning")
    st.markdown("Upload PDF, adjust binarization parameters, and submit to API")
    
    # Initialize session state
    if 'page_index' not in st.session_state:
        st.session_state.page_index = 0
    if 'images' not in st.session_state:
        st.session_state.images = []
    if 'file_bytes' not in st.session_state:
        st.session_state.file_bytes = None
    if 'filename' not in st.session_state:
        st.session_state.filename = None
    if 'api_response' not in st.session_state:
        st.session_state.api_response = None
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload PDF or Image",
        type=['pdf', 'png', 'jpg', 'jpeg', 'tiff', 'bmp'],
        help="Select a PDF or image file to process"
    )
    
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        filename = uploaded_file.name
        
        # Load images if new file
        if st.session_state.file_bytes != file_bytes:
            st.session_state.file_bytes = file_bytes
            st.session_state.filename = filename
            st.session_state.page_index = 0
            st.session_state.api_response = None
            
            if filename.lower().endswith('.pdf'):
                st.session_state.images = load_pdf_images(file_bytes)
            else:
                st.session_state.images = load_image_file(file_bytes)
            
            st.success(f"✅ Loaded {len(st.session_state.images)} page(s)")
    
    # Show controls only if images are loaded
    if st.session_state.images:
        total_pages = len(st.session_state.images)
        
        # Sidebar for parameters
        st.sidebar.header("⚙️ Binarization Parameters")
        
        st.sidebar.subheader("Adaptive Threshold")
        block_size = st.sidebar.slider(
            "Block Size (must be odd)",
            min_value=11,
            max_value=51,
            value=21,
            step=2,
            help="Size of pixel neighborhood for adaptive threshold"
        )
        
        c_value = st.sidebar.slider(
            "C Value",
            min_value=-10,
            max_value=30,
            value=3,
            help="Constant subtracted from weighted mean"
        )
        
        st.sidebar.subheader("Image Enhancement")
        brightness = st.sidebar.slider(
            "Brightness",
            min_value=-100,
            max_value=100,
            value=0,
            help="Adjust image brightness"
        )
        
        contrast = st.sidebar.slider(
            "Contrast",
            min_value=0.5,
            max_value=3.0,
            value=1.0,
            step=0.1,
            help="Adjust image contrast"
        )
        
        gamma = st.sidebar.slider(
            "Gamma Correction",
            min_value=0.3,
            max_value=3.0,
            value=1.0,
            step=0.1,
            help="Apply gamma correction"
        )
        
        enable_clahe = st.sidebar.checkbox(
            "Enable CLAHE",
            value=False,
            help="Contrast Limited Adaptive Histogram Equalization"
        )
        
        clahe_clip_limit = 2.0
        if enable_clahe:
            clahe_clip_limit = st.sidebar.slider(
                "CLAHE Clip Limit",
                min_value=1.0,
                max_value=10.0,
                value=2.0,
                step=0.5
            )
        
        enable_hist_eq = st.sidebar.checkbox(
            "Enable Histogram Equalization",
            value=False
        )
        
        st.sidebar.subheader("API Parameters")
        top_n_filter = st.sidebar.number_input(
            "Top N Filter",
            min_value=1,
            max_value=20,
            value=4,
            help="Number of top points to merge"
        )
        
        distance_threshold = st.sidebar.number_input(
            "Distance Threshold",
            min_value=10,
            max_value=100,
            value=30,
            help="Max distance for OCR line matching"
        )
        
        include_final_image = st.sidebar.checkbox(
            "Include Final Images from API",
            value=True,
            help="Request final images in ZIP format"
        )
        
        # Page navigation
        col1, col2, col3 = st.columns([1, 3, 1])
        
        with col1:
            if st.button("⬅️ Previous", disabled=(st.session_state.page_index == 0)):
                st.session_state.page_index = max(0, st.session_state.page_index - 1)
                st.rerun()
        
        with col2:
            st.markdown(f"<h3 style='text-align: center;'>Page {st.session_state.page_index + 1} / {total_pages}</h3>", 
                       unsafe_allow_html=True)
        
        with col3:
            if st.button("Next ➡️", disabled=(st.session_state.page_index >= total_pages - 1)):
                st.session_state.page_index = min(total_pages - 1, st.session_state.page_index + 1)
                st.rerun()
        
        # Get current page image
        current_image = st.session_state.images[st.session_state.page_index]
        
        # Generate binarized preview
        binarized = binarize_image_preview(
            current_image, block_size, c_value, brightness, contrast, gamma,
            enable_clahe, clahe_clip_limit, enable_hist_eq
        )
        
        # Display preview
        st.subheader("📸 Preview")
        col_orig, col_bin = st.columns(2)
        
        with col_orig:
            st.markdown("**Original Image**")
            st.image(current_image, use_container_width=True)
        
        with col_bin:
            st.markdown("**Binarized Image**")
            st.image(binarized, use_container_width=True, channels="GRAY")
        
        # Submit button
        st.markdown("---")
        if st.button("🚀 Submit to API", type="primary", use_container_width=True):
            params = {
                'top_n_filter': top_n_filter,
                'distance_threshold': distance_threshold,
                'block_size': block_size,
                'c_value': c_value,
                'brightness': brightness,
                'contrast': contrast,
                'gamma': gamma,
                'enable_clahe': enable_clahe,
                'clahe_clip_limit': clahe_clip_limit,
                'enable_hist_eq': enable_hist_eq
            }
            
            response = send_to_api(
                st.session_state.file_bytes,
                st.session_state.filename,
                params,
                include_final_image
            )
            
            if response:
                st.session_state.api_response = response
                st.success("✅ API request completed!")
        
        # Display API results
        if st.session_state.api_response:
            st.markdown("---")
            st.subheader("📊 API Results")
            
            response = st.session_state.api_response
            
            if response['type'] == 'zip':
                # Extract and display ZIP contents
                zip_bytes = response['content']
                
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_zip_path = Path(temp_dir) / "result.zip"
                    temp_zip_path.write_bytes(zip_bytes)
                    
                    with zipfile.ZipFile(temp_zip_path, 'r') as zip_ref:
                        zip_ref.extractall(temp_dir)
                        
                        # Read JSON
                        json_path = Path(temp_dir) / "result.json"
                        if json_path.exists():
                            with open(json_path, 'r', encoding='utf-8') as f:
                                json_data = json.load(f)
                            
                            # Display JSON info
                            st.json(json_data)
                            
                            # Display images for current page
                            page_idx = st.session_state.page_index
                            page_prefix = f"page{page_idx}"
                            
                            # Find all images for this page
                            image_files = list(Path(temp_dir).glob(f"{page_prefix}_*.png"))
                            
                            if image_files:
                                st.subheader(f"🖼️ Generated Images for Page {page_idx + 1}")
                                
                                # Display final image with bounding boxes if available
                                final_img_path = Path(temp_dir) / f"{page_prefix}_final.png"
                                if final_img_path.exists():
                                    final_img = cv2.imread(str(final_img_path))
                                    final_img_rgb = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
                                    
                                    # Draw bounding boxes
                                    if page_idx < len(json_data.get('pages', [])):
                                        page_data = json_data['pages'][page_idx]
                                        hocr_points = page_data.get('hocr_points', [])
                                        
                                        if hocr_points:
                                            result_img = draw_bounding_boxes(
                                                st.session_state.images[page_idx],
                                                hocr_points
                                            )
                                            st.image(result_img, caption=f"HOCR Points: {len(hocr_points)}", 
                                                   use_container_width=True)
                                            
                                            # Show details
                                            with st.expander("📝 HOCR Points Details"):
                                                for hocr in hocr_points:
                                                    idx = hocr['index']
                                                    side = hocr['side']
                                                    text = hocr['text']
                                                    bbox = hocr.get('bounding_box', {})
                                                    rect = bbox.get('rect', {})
                                                    
                                                    st.markdown(f"**{side.upper()}-{idx+1}**")
                                                    st.text(f"Position: ({rect.get('x', 0)}, {rect.get('y', 0)})")
                                                    st.text(f"Size: {rect.get('width', 0)}x{rect.get('height', 0)} px")
                                                    st.text(f"Text: {text[:100]}")
                                                    st.markdown("---")
                                
                                # Show other debug images
                                other_images = [f for f in image_files if 'final' not in f.name]
                                if other_images:
                                    with st.expander("🔍 Debug Images"):
                                        cols = st.columns(3)
                                        for i, img_path in enumerate(sorted(other_images)):
                                            with cols[i % 3]:
                                                img = cv2.imread(str(img_path))
                                                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                                st.image(img_rgb, caption=img_path.name, use_container_width=True)
            
            elif response['type'] == 'json':
                # Display JSON only
                json_data = response['content']
                st.json(json_data)
                
                # Draw bounding boxes on original image
                page_idx = st.session_state.page_index
                if page_idx < len(json_data.get('pages', [])):
                    page_data = json_data['pages'][page_idx]
                    hocr_points = page_data.get('hocr_points', [])
                    
                    if hocr_points:
                        st.subheader(f"🖼️ HOCR Bounding Boxes (Page {page_idx + 1})")
                        result_img = draw_bounding_boxes(
                            st.session_state.images[page_idx],
                            hocr_points
                        )
                        st.image(result_img, caption=f"HOCR Points: {len(hocr_points)}", 
                               use_container_width=True)
    
    else:
        st.info("👆 Please upload a PDF or image file to get started")


if __name__ == "__main__":
    main()
