from .config import MODEL_PATH, INPUT_IMAGE_PATH, PROCESSED_IMAGE_SAVE_PATH, RESULT_SAVE_PATH
from .loader import load_yolo_model,load_ocr_model, load_image
from .image_processor import get_yolo_results,save_image, enhance_image, crop_image, rotate_image_with_padding, correct_orientation_by_class_position
from .polygon_processor import expand_coordinates, find_best_polygons, find_polygon_edges_and_lengths,find_each_class_polygon_edges_and_lengths, find_horizontal_edge, find_nearest_and_parallel_edge, angle_to_horizontal, rotate_coordinates
from .visualizer import draw_best_polygons, show_rotated_image
from .ocr import perform_ocr
from .output_processor import extract_table_data, fill_missing_dates, correct_dates, clean_date, reorder_dataframe, fill_accessible_classes
from .text_editor import save_dataframe_as_text
import math
from PIL import Image, ImageOps
import os


def run_pipeline(image_path=INPUT_IMAGE_PATH, model_path=MODEL_PATH, save_directory=PROCESSED_IMAGE_SAVE_PATH, result_save_path=RESULT_SAVE_PATH):
    # Step 1: Load model and image
    model = load_yolo_model()
    original_image, image = load_image(image_path)
    reader = load_ocr_model()


    # Extract the filename (e.g., "4.jpg")
    image_filename = os.path.basename(image_path)

    # Create full save path
    save_path = os.path.join(save_directory, image_filename)


    # Step 2: Run yolo11-obb and get results
    coordinates, confidences, cls, names, names_idx_dict = get_yolo_results(model, image)

    # Step 3: Find best polygons
    coodinatesnates, confidences, best_coords = find_best_polygons(coordinates, confidences, cls, names)
    draw_best_polygons(image, best_coords, names, highlight_class=1)

    # Step 4: Find polygon edges and lengths
    edges_and_lengths = find_polygon_edges_and_lengths(coordinates)
    
    # Step 5: Find each class polygon edges and lengths
    cls_0_edges_and_lengths, cls_1_edges_and_lengths = find_each_class_polygon_edges_and_lengths(coordinates, cls)
    
    # Step 6: Find horizontal edge for class 0
    cls_0_horizontal_edge = find_horizontal_edge(cls_0_edges_and_lengths)
    
    # Step 7: Find nearest and parallel edge from table (Class:1)
    best_edge = find_nearest_and_parallel_edge(cls_0_horizontal_edge,cls_1_edges_and_lengths )
    
    # Step 8: Find angle of best edge to horizontal plane
    if best_edge:
    # Calculate the angle of the best edge to the horizontal plane
        best_edge_angle = angle_to_horizontal(best_edge)

        # Convert the angle to degrees
        best_edge_angle_deg = math.degrees(best_edge_angle.item())

        #print(f"Angle of the best edge to the horizontal plane: {best_edge_angle_deg:.2f} degrees")
    else:
        print("No best edge found.")
        
    # Step 9: Rotate image based on the best edge angle. Also add a padding to eliminate image cropping
    # Rotate the image around its center after padding it to prevent cropping
    rotated_image, pad_x, pad_y = rotate_image_with_padding(original_image, best_edge_angle_deg)
    image_pil = Image.fromarray(image)
    w,h = image_pil.size
    
    # Step 10: Visualize rotated image
    show_rotated_image(image, rotated_image, best_edge_angle_deg)

    # Step 11: Rotate coordinates based on the best edge angle
    cls_0_rotated_coordinates, cls_1_rotated_coordinates = rotate_coordinates(coordinates, best_edge_angle_deg, pad_x, pad_y, w, h, cls)

    # Step 12: Find rotated image and it's polygon's coordinates
    rotated_image, cls_0_coordinates, cls_1_coordinates = correct_orientation_by_class_position(rotated_image, cls_0_rotated_coordinates, cls_1_rotated_coordinates)
 
        # Step 14: Expand coordinates
    cls_1_expanded_coordinates = expand_coordinates(cls_1_coordinates, expansion_pixels=6)

    # Step 15: Crop image using expanded coordinates
    cropped_image = crop_image(rotated_image, cls_1_expanded_coordinates)

    # Step 16: Enhance image
    enhanced_image = enhance_image(cropped_image)

    # Step 17: save cropped images
    save_image(enhanced_image, save_path)

    result = perform_ocr(save_path)

    # Step 18: Extract table data as a dataframe
    df = extract_table_data(result)

    # Step 19: Fill missing dates
    df = fill_missing_dates(df)

    # Step 20: Correct the dates in the dataframe- looking at day, month and year values
    df = correct_dates(df)

    # Step 21: Clean date based on some miss matchings, miss dots, extra dots and whitespaces 
    df['start_date'] = df['start_date'].astype(str).apply(clean_date)
    df['expiry_date'] = df['expiry_date'].astype(str).apply(clean_date)



    # Step 22: Put all the vehicle classes to the dataframe

    # Define the custom order for class names
    custom_order = ['A1', 'A', 'B1', 'B', 'B2', 'C1', 'C', 'CE', 'D1', 'D', 'DE', 'G1', 'G', 'J', 'H']

    # Reorder the DataFrame using the custom order
    df_reordered = reorder_dataframe(df, custom_order)

 
    # Step 23: Fill all classes in the dataframe
    df = fill_accessible_classes(df_reordered)

    # Drop rows where start_date is empty or only contains whitespace
    df = df[df['start_date'].astype(str).str.strip() != '']



    # Step 24: Save the dataframe as a text file
    save_dataframe_as_text(df, image_path ,result_save_path)

    print(f"Pipeline completed. Output saved to {save_path}")
    print(f"OCR Result:\n {df}")
