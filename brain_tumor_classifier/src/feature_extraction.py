import os
import warnings
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import gabor

# Suppress numpy overflow warnings (we handle them with clipping)
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')

from .preprocess import preprocess_image


CLASS_NAMES = ["glioma", "meningioma", "pituitary", "healthy"]


def extract_glcm_features(image: np.ndarray) -> Tuple[List[float], List[str]]:
    """Extract GLCM/Haralick-like features from a grayscale image using scikit-image."""
    img_uint8 = (image * 255).astype(np.uint8)
    distances = [1, 2, 4]
    angles = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        img_uint8,
        distances=distances,
        angles=angles,
        levels=256,
        symmetric=True,
        normed=True,
    )

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    features: List[float] = []
    feature_names: List[str] = []
    
    for p in props:
        vals = graycoprops(glcm, p).ravel()
        features.extend(vals.tolist())
        # Create descriptive names: glcm_contrast_d1_a0, glcm_contrast_d1_a1, etc.
        for d_idx, d in enumerate(distances):
            for a_idx, angle in enumerate(angles):
                angle_deg = int(np.degrees(angle))
                feature_names.append(f"glcm_{p}_d{d}_a{angle_deg}")
    
    return features, feature_names


def extract_lbp_features(image: np.ndarray, P: int = 8, R: int = 1) -> Tuple[List[float], List[str]]:
    """Extract Local Binary Pattern histogram features using scikit-image."""
    img_uint8 = (image * 255).astype(np.uint8)
    lbp = local_binary_pattern(img_uint8, P=P, R=R, method="uniform")
    n_bins = P + 2  # for 'uniform'
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    
    features = hist.astype(np.float32).tolist()
    feature_names = [f"lbp_hist_bin{i}" for i in range(n_bins)]
    
    return features, feature_names


def extract_hu_moments(image: np.ndarray) -> Tuple[List[float], List[str]]:
    """Extract Hu Moments from a grayscale image."""
    img_uint8 = (image * 255).astype(np.uint8)
    moments = cv2.moments(img_uint8)
    hu = cv2.HuMoments(moments).flatten()
    # Log-scale transform for numerical stability
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    
    features = hu_log.astype(np.float32).tolist()
    feature_names = [f"hu_moment_{i}" for i in range(7)]
    
    return features, feature_names


def extract_histogram_features(image: np.ndarray, n_bins: int = 32) -> Tuple[List[float], List[str]]:
    """Extract normalized intensity histogram features."""
    hist, _ = np.histogram(image.ravel(), bins=n_bins, range=(0.0, 1.0), density=True)
    
    features = hist.astype(np.float32).tolist()
    feature_names = [f"histogram_bin{i}" for i in range(n_bins)]
    
    return features, feature_names


def extract_statistical_features(image: np.ndarray) -> Tuple[List[float], List[str]]:
    """Extract statistical features: mean, std, skewness, kurtosis, median."""
    flat = image.ravel().astype(np.float64)  # Use float64 for better precision
    
    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    
    # Handle skewness and kurtosis with error handling
    try:
        skew_val = float(stats.skew(flat))
        kurt_val = float(stats.kurtosis(flat))
    except (ValueError, RuntimeWarning):
        skew_val = 0.0
        kurt_val = 0.0
    
    # Clip extreme values to prevent overflow
    skew_val = np.clip(skew_val, -100, 100)
    kurt_val = np.clip(kurt_val, -100, 100)
    
    median_val = float(np.median(flat))
    q25 = float(np.percentile(flat, 25))
    q75 = float(np.percentile(flat, 75))
    iqr = float(q75 - q25)
    
    features = [mean_val, std_val, skew_val, kurt_val, median_val, q25, q75, iqr]
    feature_names = ["stat_mean", "stat_std", "stat_skew", "stat_kurtosis", 
                     "stat_median", "stat_q25", "stat_q75", "stat_iqr"]
    
    return features, feature_names


def extract_edge_features(image: np.ndarray) -> Tuple[List[float], List[str]]:
    """Extract edge-based features using Canny and Sobel."""
    img_uint8 = (image * 255).astype(np.uint8)
    
    # Canny edge detection
    edges = cv2.Canny(img_uint8, 50, 150)
    edge_density = float(np.sum(edges > 0) / edges.size)
    
    # Sobel gradients - use float64 and clip to prevent overflow
    sobelx = cv2.Sobel(img_uint8, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_uint8, cv2.CV_64F, 0, 1, ksize=3)
    
    # Clip values before sqrt to prevent overflow
    sobelx_sq = np.clip(sobelx**2, 0, 1e10)
    sobely_sq = np.clip(sobely**2, 0, 1e10)
    sobel_magnitude = np.sqrt(sobelx_sq + sobely_sq)
    
    # Clip magnitude to reasonable range
    sobel_magnitude = np.clip(sobel_magnitude, 0, 1e6)
    
    sobel_mean = float(np.mean(sobel_magnitude))
    sobel_std = float(np.std(sobel_magnitude))
    sobel_max = float(np.max(sobel_magnitude))
    
    features = [edge_density, sobel_mean, sobel_std, sobel_max]
    feature_names = ["edge_density", "sobel_mean", "sobel_std", "sobel_max"]
    
    return features, feature_names


def extract_gabor_features(image: np.ndarray) -> Tuple[List[float], List[str]]:
    """Extract Gabor filter features."""
    img_uint8 = (image * 255).astype(np.uint8)
    
    # Use multiple Gabor filters with different frequencies and orientations
    frequencies = [0.1, 0.2, 0.3]
    orientations = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    features: List[float] = []
    feature_names: List[str] = []
    
    for freq in frequencies:
        for theta in orientations:
            try:
                filt_real, filt_imag = gabor(img_uint8, frequency=freq, theta=theta)
                
                # Clip values before sqrt to prevent overflow
                filt_real_sq = np.clip(filt_real.astype(np.float64)**2, 0, 1e10)
                filt_imag_sq = np.clip(filt_imag.astype(np.float64)**2, 0, 1e10)
                gabor_magnitude = np.sqrt(filt_real_sq + filt_imag_sq)
                
                # Clip magnitude to reasonable range
                gabor_magnitude = np.clip(gabor_magnitude, 0, 1e6)
                
                features.append(float(np.mean(gabor_magnitude)))
                features.append(float(np.std(gabor_magnitude)))
            except (ValueError, RuntimeWarning, OverflowError):
                # If Gabor filter fails, use zeros
                features.append(0.0)
                features.append(0.0)
            
            freq_str = str(freq).replace('.', '_')
            theta_deg = int(np.degrees(theta))
            feature_names.append(f"gabor_f{freq_str}_t{theta_deg}_mean")
            feature_names.append(f"gabor_f{freq_str}_t{theta_deg}_std")
    
    return features, feature_names


def extract_region_features(image: np.ndarray) -> Tuple[List[float], List[str]]:
    """Extract region-based features using thresholding and contours."""
    img_uint8 = (image * 255).astype(np.uint8)
    
    # Otsu thresholding
    _, thresh = cv2.threshold(img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        # Largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest_contour))
        perimeter = float(cv2.arcLength(largest_contour, True))
        
        # Circularity - prevent division by zero and clip to reasonable range
        if perimeter > 1e-6:
            circularity = float(4 * np.pi * area / (perimeter ** 2))
            circularity = np.clip(circularity, 0, 10)  # Clip to reasonable range
        else:
            circularity = 0.0
        
        # Bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = float(w / h) if h > 0 else 0.0
        aspect_ratio = np.clip(aspect_ratio, 0, 100)  # Clip extreme aspect ratios
        
        extent = float(area / (w * h)) if (w * h) > 0 else 0.0
        extent = np.clip(extent, 0, 1)  # Extent should be between 0 and 1
        
        # Solidity (area / convex hull area)
        hull = cv2.convexHull(largest_contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 1e-6 else 0.0
        solidity = np.clip(solidity, 0, 1)  # Solidity should be between 0 and 1
        
        # Number of contours
        num_contours = len(contours)
    else:
        area = perimeter = circularity = aspect_ratio = extent = solidity = 0.0
        num_contours = 0
    
    # Normalize area by image size
    img_area = float(image.size)
    area_ratio = float(area / img_area) if img_area > 0 else 0.0
    area_ratio = np.clip(area_ratio, 0, 1)  # Ratio should be between 0 and 1
    
    # Clip perimeter to reasonable range
    perimeter = np.clip(perimeter, 0, 1e6)
    
    features = [area_ratio, perimeter, circularity, aspect_ratio, extent, solidity, num_contours]
    feature_names = ["region_area_ratio", "region_perimeter", "region_circularity", 
                    "region_aspect_ratio", "region_extent", "region_solidity", "region_num_contours"]
    
    return features, feature_names


def extract_features_from_image(path: str) -> Tuple[List[float], List[str], str]:
    """
    Preprocess an image and extract all feature groups.

    Returns:
        features list, feature names list, and label string (inferred from path directory).
    """
    pre_img = preprocess_image(path)  # (H, W) float32

    glcm_feats, glcm_names = extract_glcm_features(pre_img)
    lbp_feats, lbp_names = extract_lbp_features(pre_img)
    hu_feats, hu_names = extract_hu_moments(pre_img)
    hist_feats, hist_names = extract_histogram_features(pre_img)
    stat_feats, stat_names = extract_statistical_features(pre_img)
    edge_feats, edge_names = extract_edge_features(pre_img)
    gabor_feats, gabor_names = extract_gabor_features(pre_img)
    region_feats, region_names = extract_region_features(pre_img)

    features = glcm_feats + lbp_feats + hu_feats + hist_feats + stat_feats + edge_feats + gabor_feats + region_feats
    feature_names = glcm_names + lbp_names + hu_names + hist_names + stat_names + edge_names + gabor_names + region_names

    # infer label from folder name
    parts = os.path.normpath(path).split(os.sep)
    # Expect something like dataset/class_name/filename
    label = None
    for cls in CLASS_NAMES:
        if cls in parts:
            label = cls
            break
    if label is None:
        raise ValueError(f"Could not infer class label from path: {path}")

    return features, feature_names, label


def extract_features_from_dataset(dataset_root: str) -> pd.DataFrame:
    """
    Walk through dataset_root and extract features for all images.

    Returns:
        pandas DataFrame with columns: ['filepath', 'label', feature_name_0, feature_name_1, ...].
    """
    records = []
    total_count = 0
    feature_names = None
    
    for cls in CLASS_NAMES:
        class_dir = os.path.join(dataset_root, cls)
        if not os.path.isdir(class_dir):
            # Skip missing classes to be robust, but training may fail later if labels are missing.
            continue
        for fname in os.listdir(class_dir):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                continue
            fpath = os.path.join(class_dir, fname)
            try:
                feats, feat_names, label = extract_features_from_image(fpath)
                
                # Store feature names from first image
                if feature_names is None:
                    feature_names = feat_names
                elif feature_names != feat_names:
                    raise ValueError(f"Feature name mismatch! Expected {len(feature_names)} features, got {len(feat_names)}")
                
                records.append({"filepath": fpath, "label": label, "features": feats})
                total_count += 1
                if total_count % 100 == 0:
                    print(f"Processed {total_count} images so far...")
            except Exception as e:
                print(f"Warning: failed to process {fpath}: {e}")

    if not records:
        raise RuntimeError("No images were processed. Please check your dataset structure and image files.")

    if feature_names is None:
        raise RuntimeError("No feature names were extracted. Check feature extraction pipeline.")

    # Expand features list into separate columns with descriptive names
    data = []
    for rec in records:
        row = {"filepath": rec["filepath"], "label": rec["label"]}
        row.update({feature_names[i]: rec["features"][i] for i in range(len(feature_names))})
        data.append(row)

    df = pd.DataFrame(data)
    return df


def save_features(df: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)


def get_feature_names_from_csv(csv_path: str) -> List[str]:
    """Load feature column names from a saved CSV file."""
    df = pd.read_csv(csv_path)
    # Exclude non-feature columns
    feature_cols = [c for c in df.columns if c not in ["filepath", "label"]]
    return feature_cols
