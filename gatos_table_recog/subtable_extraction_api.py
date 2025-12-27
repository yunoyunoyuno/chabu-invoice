"""
Subtable Extraction API
FastAPI application สำหรับ extract HOCR points จาก PDF/images

Endpoints:
- POST /extract_subtables - Extract HOCR points with 4 corners
- POST /debug - Extract with debug images (ZIP)
- GET /health - Health check
"""
import io
import zipfile
import base64
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
import cv2
import numpy as np

from subtable_extractor import SubtableExtractor, ExtractionResult
from config import (
    DEFAULT_BLOCK_SIZE, DEFAULT_C, DEFAULT_KERNEL_LENGTH,
    DEFAULT_DISTANCE_THRESHOLD, DEFAULT_CORNER_TOLERANCE,
    DEFAULT_TOP_N_FILTER
)

app = FastAPI(
    title="Subtable Extraction API",
    description="API สำหรับ extract HOCR points (จุดตัดระหว่าง OCR กับเส้นแนวตั้ง) พร้อม 4 corners ของแต่ละจุด",
    version="1.0.0"
)

# Global extractor instance
extractor = SubtableExtractor()


@app.get("/")
async def root():
    """Root endpoint with API info"""
    return {
        "service": "Subtable Extraction API",
        "version": "1.0.0",
        "description": "Extract HOCR points (จุดตัดระหว่าง OCR line กับเส้นแนวตั้ง) พร้อม 4 corners ของแต่ละจุด",
        "endpoints": {
            "/extract_subtables": "POST - Extract HOCR points with 4 corners from PDF/image",
            "/debug": "POST - Extract with debug images (returns ZIP)",
            "/health": "GET - Health check"
        },
        "parameters": {
            "top_n_filter": f"Number of top points to merge into one (default: {DEFAULT_TOP_N_FILTER})",
            "distance_threshold": f"Max distance for OCR line matching (default: {DEFAULT_DISTANCE_THRESHOLD})",
            "include_final_image": "Include base64 encoded final image in response (default: false)"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "subtable-extraction-api"}


@app.post("/extract_subtables")
async def extract_subtables(
    file: UploadFile = File(..., description="PDF or image file"),
    top_n_filter: int = Form(DEFAULT_TOP_N_FILTER, description="จำนวนจุดบนสุดที่จะรวมเป็นจุดเดียว"),
    distance_threshold: int = Form(DEFAULT_DISTANCE_THRESHOLD, description="ระยะห่างสูงสุดสำหรับ match OCR line"),
    include_final_image: bool = Form(False, description="รวม final image ใน ZIP response หรือไม่ (default: false)"),
    # Image enhancement parameters
    block_size: int = Form(DEFAULT_BLOCK_SIZE, description="Block size for adaptive threshold (must be odd)"),
    c_value: int = Form(DEFAULT_C, description="Constant for adaptive threshold"),
    brightness: int = Form(0, description="Brightness adjustment (-100 to 100)"),
    contrast: float = Form(1.0, description="Contrast multiplier (0.5 to 3.0)"),
    gamma: float = Form(1.0, description="Gamma correction (0.3 to 3.0)"),
    enable_clahe: bool = Form(False, description="Enable CLAHE enhancement"),
    clahe_clip_limit: float = Form(2.0, description="CLAHE clip limit"),
    enable_hist_eq: bool = Form(False, description="Enable histogram equalization")
):
    """
    Extract HOCR points (จุดตัดระหว่าง OCR line กับเส้นแนวตั้ง) พร้อม 4 corners ของแต่ละจุด
    
    Parameters:
    - file: PDF or image file (required)
    - top_n_filter: จำนวนจุดบนสุดที่จะรวมเป็นจุดเดียว (default: 4)
    - distance_threshold: ระยะห่างสูงสุดสำหรับ match OCR line (default: 30)
    - include_final_image: รวม final image ใน ZIP response หรือไม่ (default: false)
    - block_size: Block size for adaptive threshold (default: 21)
    - c_value: Constant for adaptive threshold (default: 3)
    - brightness: Brightness adjustment, -100 to 100 (default: 0)
    - contrast: Contrast multiplier, 0.5 to 3.0 (default: 1.0)
    - gamma: Gamma correction, 0.3 to 3.0 (default: 1.0)
    - enable_clahe: Enable CLAHE enhancement (default: False)
    - clahe_clip_limit: CLAHE clip limit (default: 2.0)
    - enable_hist_eq: Enable histogram equalization (default: False)
    
    Returns:
    - JSON with HOCR points and their 4 corners for each page
    - If include_final_image=True: ZIP file containing result.json and page{N}_final.png images
    """
    # Validate file type
    filename = file.filename or "unknown"
    valid_extensions = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp']
    
    if not any(filename.lower().endswith(ext) for ext in valid_extensions):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(valid_extensions)}"
        )
    
    try:
        # Read file
        file_bytes = await file.read()
        
        # Create extractor with custom settings
        custom_extractor = SubtableExtractor(
            distance_threshold=distance_threshold,
            top_n_filter=top_n_filter,
            block_size=block_size,
            c_value=c_value,
            brightness=brightness,
            contrast=contrast,
            gamma=gamma,
            enable_clahe=enable_clahe,
            clahe_clip_limit=clahe_clip_limit,
            enable_hist_eq=enable_hist_eq
        )
        
        # Extract HOCR points
        results = custom_extractor.extract(
            file_bytes=file_bytes,
            filename=filename,
            include_debug=include_final_image,  # Need debug for final image
            top_n_filter=top_n_filter
        )
        
        # Build response data
        response_data = {
            "success": True,
            "filename": filename,
            "total_pages": len(results),
            "parameters": {
                "top_n_filter": top_n_filter,
                "distance_threshold": distance_threshold,
                "block_size": block_size,
                "c_value": c_value,
                "brightness": brightness,
                "contrast": contrast,
                "gamma": gamma,
                "enable_clahe": enable_clahe,
                "clahe_clip_limit": clahe_clip_limit,
                "enable_hist_eq": enable_hist_eq
            },
            "pages": [r.to_dict() for r in results]
        }
        
        # Check if any page failed
        failed_pages = [r for r in results if not r.success]
        if len(failed_pages) == len(results):
            response_data["success"] = False
            response_data["error"] = "All pages failed to process"
        
        # Return as ZIP if final image is requested
        if include_final_image:
            # Create ZIP file in memory
            zip_buffer = io.BytesIO()
            
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                # Add result JSON
                import json
                zip_file.writestr('result.json', json.dumps(response_data, indent=2, ensure_ascii=False))
                
                # Add final images for each page
                for result in results:
                    page_idx = result.page_index
                    final_image = result.debug_images.get('step6_final')
                    
                    if final_image is not None:
                        # Convert image to PNG bytes
                        if len(final_image.shape) == 2:  # Grayscale
                            image_to_save = final_image
                        else:
                            image_to_save = cv2.cvtColor(final_image, cv2.COLOR_RGB2BGR)
                        
                        _, buffer = cv2.imencode('.png', image_to_save)
                        
                        # Add to ZIP
                        image_filename = f"page{page_idx}_final.png"
                        zip_file.writestr(image_filename, buffer.tobytes())
            
            # Return ZIP file
            zip_buffer.seek(0)
            
            # Generate output filename
            base_filename = filename.rsplit('.', 1)[0] if '.' in filename else filename
            output_filename = f"{base_filename}_final.zip"
            
            return StreamingResponse(
                zip_buffer,
                media_type="application/zip",
                headers={
                    "Content-Disposition": f"attachment; filename={output_filename}"
                }
            )
        else:
            # Return JSON response
            return JSONResponse(content=response_data)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/debug")
async def debug_extraction(
    file: UploadFile = File(..., description="PDF or image file"),
    top_n_filter: int = Form(DEFAULT_TOP_N_FILTER, description="จำนวนจุดบนสุดที่จะรวมเป็นจุดเดียว"),
    distance_threshold: int = Form(DEFAULT_DISTANCE_THRESHOLD, description="ระยะห่างสูงสุดสำหรับ match OCR line"),
    # Image enhancement parameters
    block_size: int = Form(DEFAULT_BLOCK_SIZE, description="Block size for adaptive threshold (must be odd)"),
    c_value: int = Form(DEFAULT_C, description="Constant for adaptive threshold"),
    brightness: int = Form(0, description="Brightness adjustment (-100 to 100)"),
    contrast: float = Form(1.0, description="Contrast multiplier (0.5 to 3.0)"),
    gamma: float = Form(1.0, description="Gamma correction (0.3 to 3.0)"),
    enable_clahe: bool = Form(False, description="Enable CLAHE enhancement"),
    clahe_clip_limit: float = Form(2.0, description="CLAHE clip limit"),
    enable_hist_eq: bool = Form(False, description="Enable histogram equalization")
):
    """
    Extract HOCR points with debug images
    
    Returns a ZIP file containing:
    - result.json: Extraction results with HOCR points and their 4 corners
    - For each page:
      - page{N}_step1_original.png
      - page{N}_step2_binary.png
      - page{N}_step3_horizontal.png
      - page{N}_step3_vertical.png
      - page{N}_step4_intersections.png
      - page{N}_step5_ocr.png
      - page{N}_step6_final.png
    
    Parameters:
    - file: PDF or image file (required)
    - top_n_filter: จำนวนจุดบนสุดที่จะรวมเป็นจุดเดียว (default: 4)
    - distance_threshold: ระยะห่างสูงสุดสำหรับ match OCR line (default: 30)
    """
    # Validate file type
    filename = file.filename or "unknown"
    valid_extensions = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp']
    
    if not any(filename.lower().endswith(ext) for ext in valid_extensions):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(valid_extensions)}"
        )
    
    try:
        # Read file
        file_bytes = await file.read()
        
        # Create extractor with custom settings
        custom_extractor = SubtableExtractor(
            distance_threshold=distance_threshold,
            top_n_filter=top_n_filter,
            block_size=block_size,
            c_value=c_value,
            brightness=brightness,
            contrast=contrast,
            gamma=gamma,
            enable_clahe=enable_clahe,
            clahe_clip_limit=clahe_clip_limit,
            enable_hist_eq=enable_hist_eq
        )
        
        # Extract HOCR points with debug
        results = custom_extractor.extract(
            file_bytes=file_bytes,
            filename=filename,
            include_debug=True,
            top_n_filter=top_n_filter
        )
        
        # Create ZIP file in memory
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            # Add result JSON
            response_data = {
                "success": True,
                "filename": filename,
                "total_pages": len(results),
                "parameters": {
                    "top_n_filter": top_n_filter,
                    "distance_threshold": distance_threshold,
                    "block_size": block_size,
                    "c_value": c_value,
                    "brightness": brightness,
                    "contrast": contrast,
                    "gamma": gamma,
                    "enable_clahe": enable_clahe,
                    "clahe_clip_limit": clahe_clip_limit,
                    "enable_hist_eq": enable_hist_eq
                },
                "pages": [r.to_dict() for r in results]
            }
            
            import json
            zip_file.writestr('result.json', json.dumps(response_data, indent=2, ensure_ascii=False))
            
            # Add debug images for each page
            for result in results:
                page_idx = result.page_index
                
                for step_name, image in result.debug_images.items():
                    if image is not None:
                        # Convert image to PNG bytes
                        if len(image.shape) == 2:  # Grayscale
                            image_to_save = image
                        else:
                            image_to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        
                        _, buffer = cv2.imencode('.png', image_to_save)
                        
                        # Add to ZIP
                        image_filename = f"page{page_idx}_{step_name}.png"
                        zip_file.writestr(image_filename, buffer.tobytes())
        
        # Return ZIP file
        zip_buffer.seek(0)
        
        # Generate output filename
        base_filename = filename.rsplit('.', 1)[0] if '.' in filename else filename
        output_filename = f"{base_filename}_debug.zip"
        
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename={output_filename}"
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
