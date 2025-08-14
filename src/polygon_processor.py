import numpy as np
import cv2
import torch
import math


def expand_coordinates(coordinates, expansion_pixels=6):
    """
    Expands the coordinates of a polygon by a given factor.

    Args:
        coordinates (list of tuples): List of (x, y) tuples representing the polygon's vertices.
        expansion_factor (float): Factor by which to expand the polygon.

    Returns:
        list of tuples: New list of (x, y) tuples representing the expanded polygon.
    """
    expanded_coordinates =[]
    expand_pixel_no = expansion_pixels

    if coordinates is not False:
        for poly in coordinates:
            poly_arr = np.array(poly)

            # Compute center X of the polygon
            center_x = np.mean(poly_arr[:, 0])

            expanded_poly = []
            for x, y in poly_arr:
                # Push points outward from center_x by 5 pixels
                if x < center_x:
                    x_new = x - expand_pixel_no
                else:
                    x_new = x + expand_pixel_no
                expanded_poly.append([x_new, y])

            expanded_coordinates.append(expanded_poly)
    else:
        expanded_coordinates = False

    return expanded_coordinates

    

def find_best_polygons(label_coordinates, label_confidences, cls, names):
    """
    Find the best polygons based on their confidence scores.

    Args:
        image (PIL.Image.Image): Input image.
        coordinates (list oflists): List of (x, y) lists representing the polygon's vertices.
        confidences (list): List of confidence scores for each polygon.
        cls (list): List of class labels for each polygon.
        names (dict): Dictionary mapping class IDs to class names.

    Returns:
        list of tuples: List of (x, y) tuples representing the best polygons.
    """

    # Reset final output lists
    coordinates = []
    confidences = []

    # Store best coordinates for each class
    best_coords = {}  # {class_id: (confidence, coords)}

    # Step 1: Pick best prediction for each class
    for i, label in enumerate(cls):
        conf = label_confidences[i]
        coord = label_coordinates[i]

        if label not in best_coords or conf > best_coords[label][0]:
            best_coords[label] = (conf, coord)

    # Step 2: Process best for each class
    for label, (conf, coord) in best_coords.items():
        coordinates.append(coord)
        confidences.append(conf)

    return coordinates, confidences, best_coords



def find_polygon_edges_and_lengths(coordinates):
    """
    Find the edges and lengths of the polygons.

    Args:
        coordinates (list of lists): List of (x, y) lists representing the polygon's vertices.

    Returns:
        list of tuples: List of (edge_length, edge_coordinates) tuples.
    """
    # Calculate edges and their lengths
    edges_and_lengths = []

    for polygon in coordinates:
        edges = []
        lengths = []
        num_points = len(polygon)
        
        for i in range(num_points):
            p1 = polygon[i]
            p2 = polygon[(i + 1) % num_points]  # Next point, wrapping around
            length = calculate_distance(p1, p2)
            
            edges.append((p1, p2))
            lengths.append(length)
        
        # Store edges and lengths for the current polygon
        edges_and_lengths.append({
            'edges': edges,
            'lengths': lengths
        })
        

    return edges_and_lengths


def find_each_class_polygon_edges_and_lengths(coordinates, cls):
    """
    Find the edges and lengths of the polygons.

    Args:
        coordinates (list of lists): List of (x, y) lists representing the polygon's vertices.

    Returns:
        list of tuples: List of (edge_length, edge_coordinates) tuples.
    """

    # Initialize separate storage per class
    cls_0_edges_and_lengths = []
    cls_1_edges_and_lengths = []

    # Loop through each polygon and class
    for polygon, label in zip(coordinates, cls):
        edges = []
        lengths = []
        num_points = len(polygon)

        for i in range(num_points):
            p1 = polygon[i]
            p2 = polygon[(i + 1) % num_points]
            edges.append((p1, p2))
            lengths.append(calculate_distance(p1, p2))

        result = {
            'edges': edges,
            'lengths': lengths
        }

        # Sort into class-specific groups
        if int(label.item()) == 0:
            cls_0_edges_and_lengths.append(result)
        elif int(label.item()) == 1:
            cls_1_edges_and_lengths.append(result)

    return cls_0_edges_and_lengths, cls_1_edges_and_lengths

def calculate_distance(p1, p2):
        return torch.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)


def find_horizontal_edge(edges_and_lengths):
    """
    Find the longest horizontal edge from the list of edges and lengths.

    Args:
        edges_and_lengths (list of tuples): List of (edge_length, edge_coordinates) tuples.

    Returns:
        tuple: The longest horizontal edge
    """
    

    # Initialize variable to store the longest edge in class 0
    horizontal_edge = None
    max_length = 0  # Start with a very small number

    # Loop through all class 0 polygons
    for poly in edges_and_lengths:
        for edge, length in zip(poly['edges'], poly['lengths']):
            if length > max_length:
                max_length = length
                horizontal_edge = edge  # Save the longest edge



    '''
    # Print the result
    if horizontal_edge:
        p1, p2 = horizontal_edge
        print("Longest edge in class 0 polygon:")
        print(f"  Edge: {p1.tolist()} -> {p2.tolist()} | Length: {max_length.item()}")
    else:
        print("No class 0 polygon found.")
    '''
    return horizontal_edge


def find_nearest_and_parallel_edge(cls_0_horizontal_edge,cls_1_edges_and_lengths ):
    # Angle of the horizontal edge
    h_angle = angle_between(cls_0_horizontal_edge[0], cls_0_horizontal_edge[1])

    # Step 2–4: Search for closest, most parallel edge in class 1
    best_edge = None
    best_score = float('inf')  # Lower is better (combined angle + distance)

    for poly in cls_1_edges_and_lengths:
        for edge in poly['edges']:
            angle = angle_between(edge[0], edge[1])
            angle_diff = torch.abs(torch.remainder(h_angle - angle + math.pi, 2 * math.pi) - math.pi)  # shortest angular diff
            dist = edge_distance(cls_0_horizontal_edge, edge)
            
            # Combine angle diff and distance into a score (can weight them if needed)
            score = angle_diff.item() + dist.item()

            if score < best_score:
                best_score = score
                best_edge = edge

    return best_edge



def angle_between(p1, p2):
    """Return angle in radians of the vector from p1 to p2."""
    v = p2 - p1
    return torch.atan2(v[1], v[0])  # angle in y/x

def midpoint(p1, p2):
    return (p1 + p2) / 2

def edge_distance(edge1, edge2):
    """Compute Euclidean distance between midpoints of two edges."""
    m1 = midpoint(edge1[0], edge1[1])
    m2 = midpoint(edge2[0], edge2[1])
    return torch.norm(m1 - m2)

def angle_to_horizontal(edge):
    p1, p2 = edge
    dy = p2[1] - p1[1]
    dx = p2[0] - p1[0]
    return torch.atan2(dy, dx)





def rotate_coordinates(coordinates, angle_deg, pad_x, pad_y, w, h, cls):
    """
    Rotate coordinates around a center point.
    Args:
        coordinates (list of tuples): List of (x, y) tuples representing the polygon's vertices.
        angle_deg (float): Rotation angle in degrees (positive: counter-clockwise).
        center (tuple): Center point around which to rotate.

    Returns:
        list of tuples: New list of (x, y) tuples representing the rotated polygon.
    """

    rotation_angle = -angle_deg
    # Convert angle to radians
    theta = np.radians(-rotation_angle)

    # Center of the padded image
    cx, cy = (w + 2 * pad_x) / 2, (h + 2 * pad_y) / 2

    # Rotation matrix
    rotation_matrix = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)]
    ])

    # Initialize class-wise rotated coordinates
    cls_0_rotated_coordinates = []
    cls_1_rotated_coordinates = []

    # Rotate each polygon
    for coord, label in zip(coordinates, cls):
        coord = np.array(coord).reshape(-1, 2)  # Reshape to Nx2
        coord += np.array([pad_x, pad_y])       # Shift due to padding
        centered = coord - [cx, cy]             # Centering
        rotated = (rotation_matrix @ centered.T).T + [cx, cy]  # Rotate and shift back
        if label == 0:
            cls_0_rotated_coordinates.append(rotated.tolist())
        elif label == 1:
            cls_1_rotated_coordinates.append(rotated.tolist())

    # Set to False if empty
    if not cls_0_rotated_coordinates:
        cls_0_rotated_coordinates = False
    if not cls_1_rotated_coordinates:
        cls_1_rotated_coordinates = False


    return cls_0_rotated_coordinates, cls_1_rotated_coordinates