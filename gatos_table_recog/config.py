"""
Configuration settings for Subtable Extraction API
"""
import os

# Azure OCR Settings
AZURE_ENDPOINT = os.getenv("AZURE_OCR_ENDPOINT", "https://ocryunonova.cognitiveservices.azure.com/")
AZURE_KEY = os.getenv("AZURE_OCR_KEY")  # Set this environment variable with your Azure Form Recognizer key

# Image Processing Settings
DEFAULT_BLOCK_SIZE = 21
DEFAULT_C = 3
DEFAULT_KERNEL_LENGTH = 25
DEFAULT_DISTANCE_THRESHOLD = 30
DEFAULT_CORNER_TOLERANCE = 50

# Top N filter - จำนวนจุดบนสุดที่จะถูกรวมเป็นจุดเดียว
DEFAULT_TOP_N_FILTER = 4

# PDF Settings
DEFAULT_DPI = 200

# Image Enhancement Settings
DEFAULT_BRIGHTNESS = 0  # -100 to 100
DEFAULT_CONTRAST = 1.0  # 0.5 to 3.0
DEFAULT_GAMMA = 1.0  # 0.3 to 3.0
DEFAULT_ENABLE_CLAHE = False
DEFAULT_CLAHE_CLIP_LIMIT = 2.0
DEFAULT_CLAHE_TILE_GRID_SIZE = (8, 8)
DEFAULT_ENABLE_HIST_EQ = False
