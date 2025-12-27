# Subtable Extraction API

API สำหรับ extract HOCR points (จุดตัดระหว่าง OCR line กับเส้นแนวตั้ง) พร้อม 4 corners ของแต่ละจุดจากเอกสาร PDF หรือภาพ โดยอ้างอิงจาก `table_intersect_human_research.ipynb` cell 15

## คำอธิบาย

API นี้ใช้สำหรับ:
1. อ่านเอกสาร PDF หรือภาพ
2. ตรวจจับเส้นตารางแนวนอนและแนวตั้ง
3. ใช้ Azure OCR เพื่อหาตำแหน่ง text lines
4. หาจุดตัด (HOCR points) ระหว่าง OCR lines กับเส้นแนวตั้ง
5. **คืน 4 corners ของแต่ละ HOCR point** (ไม่ใช่ทุก bounding box ของ OCR)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start API Server

```bash
python3 -m uvicorn subtable_extraction_api:app --host 0.0.0.0 --port 8001
```

หรือ

```bash
python3 subtable_extraction_api.py
```

### 3. Test API

```bash
curl http://localhost:8001/health
```

## Endpoints

### GET `/`

ข้อมูลทั่วไปของ API

### GET `/health`

Health check

**Response:**
```json
{"status": "healthy", "service": "subtable-extraction-api"}
```

### POST `/extract_subtables`

Extract HOCR points (จุดตัดระหว่าง OCR กับเส้นแนวตั้ง) พร้อม 4 corners ของแต่ละจุดจาก PDF หรือ image

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file` | File | required | PDF หรือ image file |
| `top_n_filter` | int | 4 | จำนวนจุดบนสุดที่จะรวมเป็นจุดเดียว |
| `distance_threshold` | int | 30 | ระยะห่างสูงสุดสำหรับ match OCR line |
| `include_final_image` | bool | false | รวม final image ใน ZIP response หรือไม่ |
| **Image Enhancement Parameters** |
| `block_size` | int | 21 | Block size for adaptive threshold (must be odd, 11-51) |
| `c_value` | int | 3 | Constant for adaptive threshold (-10 to 30) |
| `brightness` | int | 0 | Brightness adjustment (-100 to 100) |
| `contrast` | float | 1.0 | Contrast multiplier (0.5 to 3.0) |
| `gamma` | float | 1.0 | Gamma correction (0.3 to 3.0) |
| `enable_clahe` | bool | false | Enable CLAHE enhancement |
| `clahe_clip_limit` | float | 2.0 | CLAHE clip limit (1.0 to 10.0) |
| `enable_hist_eq` | bool | false | Enable histogram equalization |

**Example Request (cURL):**
```bash
curl -X POST "http://localhost:8001/extract_subtables" \
  -F "file=@foodland/Foodland_page2.pdf" \
  -F "top_n_filter=4" \
  -F "distance_threshold=30" \
  -F "block_size=21" \
  -F "c_value=3" \
  -F "brightness=0" \
  -F "contrast=1.0" \
  -F "gamma=1.0" \
  -F "enable_clahe=false" \
  -F "clahe_clip_limit=2.0" \
  -F "enable_hist_eq=false" \
  -F "include_final_image=false"
```

**Example Request (Python):**
```python
import requests

with open("foodland/Foodland_page2.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8001/extract_subtables",
        files={"file": f},
        data={
            "top_n_filter": 4,
            "distance_threshold": 30,
            "include_final_image": "false"
        }
    )

print(response.json())
```

**Response:**
```json
{
  "success": true,
  "filename": "Foodland_page2.pdf",
  "total_pages": 1,
  "parameters": {
    "top_n_filter": 4,
    "distance_threshold": 30,
    "block_size": 21,
    "c_value": 3,
    "brightness": 0,
    "contrast": 1.0,
    "gamma": 1.0,
    "enable_clahe": false,
    "clahe_clip_limit": 2.0,
    "enable_hist_eq": false
  },
  "pages": [
    {
      "success": true,
      "page_index": 0,
      "image_size": {"width": 1654, "height": 2340},
      "hocr_points_count": 5,
      "hocr_points": [
        {
          "index": 0,
          "line_id": 1,
          "hocr_y": 128,
          "text": "ชนิดสินค้า",
          "corners": {
            "top_left": {"x": 229, "y": 116},
            "top_mid": {"x": 891, "y": 117},
            "bottom_left": {"x": 220, "y": 1826},
            "bottom_mid": {"x": 883, "y": 1827}
          }
        }
      ]
    }
  ]
}
```

**คำอธิบาย Response:**
- `hocr_points_count`: จำนวน HOCR points ที่เจอ
- `hocr_points`: รายการ HOCR points แต่ละจุด
  - `line_id`: 1 = ฝั่งซ้าย (คืน top_left, top_mid, bottom_left, bottom_mid), 3 = ฝั่งขวา (คืน top_mid, top_right, bottom_mid, bottom_right)
  - `hocr_y`: ตำแหน่ง Y ของ HOCR point
  - `text`: text จาก OCR ที่จุดนี้
  - `corners`: 4 จุดมุมของ HOCR point นี้ (ไม่ใช่ทุก bounding box ของ OCR)

### POST `/debug`

Extract HOCR points พร้อม debug images (return เป็น ZIP file)

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file` | File | required | PDF หรือ image file |
| `top_n_filter` | int | 4 | จำนวนจุดบนสุดที่จะรวมเป็นจุดเดียว |
| `distance_threshold` | int | 30 | ระยะห่างสูงสุดสำหรับ match OCR line |

**Example Request:**
```bash
curl -X POST "http://localhost:8001/debug" \
  -F "file=@foodland/Foodland_page2.pdf" \
  -F "top_n_filter=4" \
  -o output_debug.zip
```

**ZIP Contents:**
```
output_debug.zip
├── result.json              # ผลลัพธ์การ extract
├── page0_step1_original.png # ภาพต้นฉบับ
├── page0_step2_binary.png   # ภาพ binary (adaptive threshold)
├── page0_step3_horizontal.png # เส้นแนวนอนที่ตรวจพบ
├── page0_step3_vertical.png   # เส้นแนวตั้งที่ตรวจพบ
├── page0_step4_intersections.png # จุดตัดของเส้น
├── page0_step5_ocr.png        # ผลลัพธ์ OCR
└── page0_step6_final.png      # ภาพสุดท้ายพร้อม HOCR points และ 4 corners
```

## Parameters Explanation

### `top_n_filter`

ควบคุมการรวมจุดบนสุดให้เป็นจุดเดียว

- **Default:** 4
- **Logic:** ถ้ามีจุดตัดมากกว่า `top_n_filter` จุด จะเลือกเฉพาะจุดบนสุด (จุดแรก) แล้วต่อด้วยจุดที่ `top_n_filter+1` เป็นต้นไป
- **Example:** ถ้า `top_n_filter=4` และมี 7 จุด จะได้: จุด 1, จุด 5, จุด 6, จุด 7
- **ตามที่ระบุใน notebook cell 13-14**

```python
# Logic in code
if len(sorted_points) > top_n_filter:
    result = [sorted_points[0]] + sorted_points[top_n_filter:]
else:
    result = [sorted_points[0]] if sorted_points else []
```

### `distance_threshold`

ระยะห่างสูงสุด (pixels) ที่ใช้ match OCR line กับเส้นแนวตั้ง

- **Default:** 30
- **Higher value:** รับ OCR lines ที่ไกลจากเส้นแนวตั้งมากขึ้น
- **Lower value:** เข้มงวดกว่า รับเฉพาะ OCR lines ที่อยู่ใกล้เส้นแนวตั้ง

## Environment Variables

```bash
# Azure OCR Settings (optional - มี default ใน config.py)
export AZURE_OCR_ENDPOINT="https://your-endpoint.cognitiveservices.azure.com/"
export AZURE_OCR_KEY="your-api-key"
```

## File Structure

```
gatos_table_recog/
├── config.py                          # Configuration settings
├── subtable_extractor.py              # Core extraction module
├── subtable_extraction_api.py         # FastAPI application
├── streamlit_binarization_viewer.py   # Streamlit UI for parameter tuning
├── test_api.py                        # Test client
├── requirements.txt                   # Dependencies
├── Dockerfile                         # Docker container definition
├── .dockerignore                      # Docker ignore patterns
└── README_SUBTABLE_API.md             # This documentation
```

## Streamlit UI

Interactive web interface สำหรับ tune binarization parameters และ visualize ผลลัพธ์:

```bash
streamlit run streamlit_binarization_viewer.py
```

**Features:**
- Upload PDF และ navigate แต่ละหน้าด้วยปุ่ม Previous/Next
- Preview original และ binarized image แบบ real-time
- ปรับ parameters ด้วย sliders (block_size, c_value, brightness, contrast, gamma, CLAHE, histogram equalization)
- Submit ไปยัง API และแสดง HOCR points พร้อม bounding boxes
- แสดง debug images จาก API response

## Docker

```bash
# Build
docker build -t subtable-extraction-api .

# Run
docker run -p 8001:8001 subtable-extraction-api
```

## Test Client

```bash
# Test basic endpoints
python3 test_subtable_api.py

# Test with a file
python3 test_subtable_api.py foodland/Foodland_page2.pdf

# Test with custom top_n_filter
python3 test_subtable_api.py foodland/Foodland_page2.pdf 3
```
