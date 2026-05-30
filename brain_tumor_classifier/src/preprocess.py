import cv2
import numpy as np
from typing import Tuple


def preprocess_image(path: str, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Preprocess an MRI image.

    Steps:
    - Read image from path
    - Resize to target_size
    - Convert to grayscale
    - Apply CLAHE
    - Apply Gaussian blur
    - Normalize to [0, 1]

    Returns:
        preprocessed grayscale image as float32 numpy array with shape (H, W).
    """
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image from path: {path}")

    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)

    # Gaussian blur for noise reduction
    blurred = cv2.GaussianBlur(clahe_img, (5, 5), 0)

    # Normalize to [0,1]
    norm = blurred.astype(np.float32) / 255.0

    return norm




