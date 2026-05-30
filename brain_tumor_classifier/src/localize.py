import os
from typing import Tuple, Optional

import cv2
import numpy as np

from .preprocess import preprocess_image
from .feature_extraction import CLASS_NAMES


def localize_tumor_on_image(
    image_path: str,
    predicted_label: str,
    output_dir: str = "outputs/predictions",
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[str]]:
    """
    Localize tumor using simple thresholding + contours on the CLAHE-preprocessed image.

    Args:
        image_path: path to original image.
        predicted_label: predicted class label; if 'healthy' no bounding box is drawn.
        output_dir: where to save annotated image.

    Returns:
        (bbox, saved_path)
        bbox: (x, y, w, h) or None if no tumor (or healthy class).
        saved_path: path to annotated image or None.
    """
    if predicted_label == "healthy":
        return None, None

    # Preprocess (CLAHE, blur, normalize)
    pre_img = preprocess_image(image_path)  # (H, W) float32 in [0,1]
    img_uint8 = (pre_img * 255).astype(np.uint8)

    # Threshold to obtain bright regions (potential tumor)
    _, th = cv2.threshold(img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find contours
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    # largest contour by area
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    bbox = (x, y, w, h)

    # Draw on original color image resized the same way as preprocess
    orig = cv2.imread(image_path)
    if orig is None:
        return bbox, None

    orig_resized = cv2.resize(orig, (pre_img.shape[1], pre_img.shape[0]), interpolation=cv2.INTER_AREA)
    cv2.rectangle(orig_resized, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(
        orig_resized,
        predicted_label,
        (x, max(0, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(image_path)
    save_name = f"annotated_{predicted_label}_{base_name}"
    save_path = os.path.join(output_dir, save_name)
    cv2.imwrite(save_path, orig_resized)

    return bbox, save_path




