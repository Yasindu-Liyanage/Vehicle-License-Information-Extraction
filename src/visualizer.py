import cv2
import matplotlib.pyplot as plt
import numpy as np


def draw_rotated_box(image, xywhr, color, thickness=2):
    """
    Draw a rotated rectangle on the image using (x, y, w, h, r)
    """
    x, y, w, h, angle = xywhr
    # Convert to float32
    rect = ((x, y), (w, h), angle)
    box = cv2.boxPoints(rect)
    box = np.int0(box)  # Round and convert to int
    cv2.polylines(image, [box], isClosed=True, color=color, thickness=thickness)

def draw_and_display(image, results, colors=None):
    """
    Draw rotated bounding boxes from YOLO OBB results.
    """
    for result in results:
        obb = result.obb
        if obb is not None:
            for i, box in enumerate(obb.xywhr.cpu().numpy()):
                color = colors[i % len(colors)] if colors else (0, 255, 0)
                draw_rotated_box(image, box, color=color)

    rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(rgb_img)
    plt.axis("off")
    plt.title("Rotated Bounding Boxes")
    plt.show()



def draw_best_polygons(image_copy, best_coords, names, highlight_class=1, show=True, save_path=None):
    image = image_copy.copy()
    """
    Draw the best polygons and optionally highlight one class with coordinates.

    Args:
        image (np.ndarray): BGR image (OpenCV).
        best_coords (dict): {class_id: (confidence, coordinates)}
        names (dict): Mapping from class ID to class name.
        highlight_class (int): Class ID to highlight with dots and labels.
        show (bool): Whether to show the image using plt.
        save_path (str): Optional path to save the drawn image.
    """
    for label, (conf, coord) in best_coords.items():
        class_name = names.get(label, str(label))
        print(f"Best '{class_name}' coordinate (conf {conf:.2f}): {coord.flatten()}")

       
        # Unpack coordinates
        x1, y1, x2, y2, x3, y3, x4, y4 = coord.flatten()
        pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32).reshape((-1, 1, 2))

        # Draw polygon
        cv2.polylines(image, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

        # Highlight this class
        if label == highlight_class:
            for (x, y) in [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]:
                cv2.circle(image, (int(x), int(y)), 5, (0, 0, 255), -1)
                cv2.putText(image, f'({int(x)}, {int(y)})', (int(x) + 5, int(y) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    if show or save_path:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if show:
            plt.imshow(image_rgb)
            plt.title("Class 1 Marked + All Polygons")
            plt.axis("off")
            plt.show()
        if save_path:
            cv2.imwrite(save_path, image)


def show_rotated_image(image, rotated_image, rotation_angle):
    """
    Show original and rotated PIL images side by side.

    Args:
        image_pil (PIL.Image.Image): Original image.
        rotated_image (PIL.Image.Image): Rotated image.
        rotation_angle (float): Angle in degrees used for rotation.
    """
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    axs[0].imshow(image)
    axs[0].set_title("Original Image")
    axs[0].axis('off')

    axs[1].imshow(rotated_image)
    axs[1].set_title(f"Rotated (No Cropping)\n{rotation_angle:.2f}°")
    axs[1].axis('off')

    plt.tight_layout()
    plt.show()

