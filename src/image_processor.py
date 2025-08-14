from PIL import Image, ImageEnhance, ImageOps
import numpy as np
import os
import math


def get_yolo_results(model, image):
    """
    Run the YOLO model on the image and return the results.
    :param model: YOLO model object
    :param image: Image to process
    :return: Results from the model
    """
    results = model(image)  # Assume model returns predictions compatible with your processing
    coordinates = results[0].obb.xyxyxyxy
    confidences = results[0].obb.conf
    cls = results[0].obb.cls
    names = results[0].names

    names_idx_dict = {v: k for k, v in names.items()}    
    
    return coordinates, confidences, cls, names, names_idx_dict

def save_image(image, save_path):
    """
    Save the image to the specified path.
    :param image: PIL Image object
    :param path: Path to save the image
    """

    # Create only the directory, not the file name
    directory = os.path.dirname(save_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    
    if image is not None:
        image.save(save_path)
    else:
        print("No image to save")


def enhance_image(image, sharp_boost= 4, contrast_boost=1.3):
    """
    Enhance the image by increasing size, sharpness and contrast.
    This is a placeholder for actual image processing logic.
    """

    width, height = image.size
    resized_image = image.resize((width * 2, height * 2), Image.LANCZOS)

    # Enhance sharpness
    sharpener = ImageEnhance.Sharpness(resized_image)
    sharpened_image = sharpener.enhance(sharp_boost)  # 1.0 = original, >1 = sharper

    # Enhance contrast
    contrast_enhancer = ImageEnhance.Contrast(sharpened_image)
    image = contrast_enhancer.enhance(contrast_boost)  # Slight contrast boost
    return image


def crop_image(image, coordinates):
    """
    Crop the image to the specified bounding box.
    :param image: PIL Image object
    :param coordinates: List of lists [[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]] defining the bounding box
    :return: Cropped PIL Image object
    """

    if coordinates is not False:
    # Combine all points into one array
        all_points = np.concatenate([np.array(poly) for poly in coordinates], axis=0)

        # Get bounding box
        min_x = int(np.floor(np.min(all_points[:, 0])))
        max_x = int(np.ceil(np.max(all_points[:, 0])))
        min_y = int(np.floor(np.min(all_points[:, 1])))
        max_y = int(np.ceil(np.max(all_points[:, 1])))

        # Crop the region from the rotated image
        cropped_image = image.crop((min_x, min_y, max_x, max_y))
    else:
        cropped_image = None
    
    return cropped_image


def rotate_image_with_padding(image, angle_deg):
    """
    Rotate the image around its center after padding it to prevent cropping.

    Args:
        original_image (np.ndarray): Original OpenCV BGR image.
        angle_deg (float): Rotation angle in degrees (positive: counter-clockwise).

    Returns:
        tuple: (original PIL image, rotated PIL image)
    """
    
    image_pil = Image.fromarray(image)

    w, h = image_pil.size
    diagonal = int(math.sqrt(w**2 + h**2))
    pad_x = (diagonal - w) // 2
    pad_y = (diagonal - h) // 2

    padded_image = ImageOps.expand(image_pil, border=(pad_x, pad_y, pad_x, pad_y), fill='white')
    rotated_image = padded_image.rotate(-angle_deg, resample=Image.BICUBIC, expand=False)

    return rotated_image, pad_x, pad_y




from PIL import Image
import numpy as np

def correct_orientation_by_class_position(rotated_image, cls_0_rotated_coordinates, cls_1_rotated_coordinates):
    """
    Rotates the image and polygon coordinates by 180° if class 0 appears above class 1,
    assuming class 0 should be below class 1 in correct orientation.

    Args:
        rotated_image (PIL.Image.Image): The image to possibly rotate.
        cls_0_rotated_coordinates (list or bool): Polygon coordinates for class 0.
        cls_1_rotated_coordinates (list or bool): Polygon coordinates for class 1.

    Returns:
        PIL.Image.Image: Possibly rotated image.
        list: Possibly rotated class 0 coordinates.
        list: Possibly rotated class 1 coordinates.
    """

    avg_y_0 = average_y(cls_0_rotated_coordinates)
    avg_y_1 = average_y(cls_1_rotated_coordinates)

    print(f"Class 0 average Y: {avg_y_0}")
    print(f"Class 1 average Y: {avg_y_1}")

    # If class 0 is not below class 1, rotate everything 180°
    if avg_y_0 is not None and avg_y_1 is not None and avg_y_0 < avg_y_1:
        print("Rotating image and coordinates by 180°...")

        rotated_image = rotated_image.rotate(180, resample=Image.BICUBIC, expand=False)
        cx, cy = rotated_image.size[0] / 2, rotated_image.size[1] / 2

        rot180 = np.array([[-1, 0], [0, -1]])

        #Rotate coordinates of polygons
        def rotate_coords_180(coords):
            if coords is False:
                return False
            rotated_coords = []
            for poly in coords:
                arr = np.array(poly)
                centered = arr - [cx, cy]
                rotated = (rot180 @ centered.T).T + [cx, cy]
                rotated_coords.append(rotated.tolist())
            return rotated_coords

        cls_0_rotated_coordinates = rotate_coords_180(cls_0_rotated_coordinates)
        cls_1_rotated_coordinates = rotate_coords_180(cls_1_rotated_coordinates)

    return rotated_image, cls_0_rotated_coordinates, cls_1_rotated_coordinates


def average_y(coords):
    if coords is False:
        return None
    all_y = [pt[1] for poly in coords for pt in poly]
    return np.mean(all_y) if all_y else None