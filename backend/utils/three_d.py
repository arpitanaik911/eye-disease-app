import cv2
import numpy as np
import json
import os

def generate_3d(input_path, output_json_path):
    """Generate height-map JSON for Three.js interactive 3D viewer."""

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Image not found at: {input_path}")

    fundus = cv2.imread(input_path)
    if fundus is None:
        raise ValueError("Image broken or unreadable.")

    green = fundus[:, :, 1]
    gray = cv2.equalizeHist(green)
    height_map = cv2.GaussianBlur(gray, (15, 15), 0)

    h, w = height_map.shape

    # Normalize for WebGL
    Z = height_map.astype(float)
    Z = (Z - Z.min()) / (Z.max() - Z.min() + 1e-8)

    data = {
        "width": int(w),
        "height": int(h),
        "z_values": Z.flatten().tolist()
    }

    with open(output_json_path, "w") as f:
        json.dump(data, f)

    return output_json_path
