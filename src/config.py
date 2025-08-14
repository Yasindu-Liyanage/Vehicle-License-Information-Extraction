# Configuration file for paths

import os

# Base project directory
BASE_DIR = "C:/Users/User/Desktop/PickMe/FINAL CODE/VEHICLE LICENSE PROJECT/results"
input_img = "3.jpg"

# Paths
MODEL_PATH = os.path.join("models", "best.pt")
INPUT_IMAGE_PATH = os.path.join("Dataset", input_img)
PROCESSED_IMAGE_SAVE_PATH = os.path.join(BASE_DIR, "outputs")
RESULT_SAVE_PATH = os.path.join(BASE_DIR, "final_results")
