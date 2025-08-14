import easyocr


def perform_ocr(image_path):
    """
    Perform OCR on the given image using EasyOCR.
    
    Args:
        image_path (str): Path to the image file.
        
    Returns:
        list: List of detected text strings.
    """
    # Initialize EasyOCR Reader
    reader = easyocr.Reader(['en'])

    # Perform OCR on the image
    result = reader.readtext(image_path)

    # Extract and return the detected text
    return result

