from ultralytics import YOLO
import easyocr
import cv2
from src.config import MODEL_PATH

def load_yolo_model():
    """Load the YOLO model from the specified path."""
    model = YOLO(MODEL_PATH)
    return model

def load_ocr_model():
    """Load the OCR model from the specified path."""
    # Placeholder for OCR model loading logic
    # For example, using EasyOCR or any other OCR library
    ocr_model  = easyocr.Reader(['en'])
    return ocr_model


def load_image(image_path):
    """Load the image from the specified path."""
    original_img = cv2.imread(image_path)
    image_copy = original_img.copy()
    return original_img, image_copy
