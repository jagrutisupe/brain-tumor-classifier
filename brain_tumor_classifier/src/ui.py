import os
import sys
import tempfile

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

from src.feature_extraction import (
    CLASS_NAMES,
    extract_glcm_features,
    extract_histogram_features,
    extract_hu_moments,
    extract_lbp_features,
    extract_statistical_features,
    extract_edge_features,
    extract_gabor_features,
    extract_region_features,
)
from src.preprocess import preprocess_image
from src.localize import localize_tumor_on_image
from src.explain import generate_instance_explanation_bar, create_simple_shap_plot, explain_prediction_catboost


MODEL_PATH = "models/catboost_model.cbm"
FEATURES_CSV_PATH = "outputs/features.csv"


@st.cache_resource
def load_trained_model() -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)
    return model


@st.cache_resource
def load_feature_metadata():
    df = pd.read_csv(FEATURES_CSV_PATH)
    # Exclude non-feature columns (filepath, label)
    feature_cols = [c for c in df.columns if c not in ["filepath", "label"]]
    return feature_cols


def extract_features_for_uploaded_image(img_path: str, feature_names):
    """Recreate the same feature vector pipeline as training."""
    pre_img = preprocess_image(img_path)

    glcm_feats, glcm_names = extract_glcm_features(pre_img)
    lbp_feats, lbp_names = extract_lbp_features(pre_img)
    hu_feats, hu_names = extract_hu_moments(pre_img)
    hist_feats, hist_names = extract_histogram_features(pre_img)
    stat_feats, stat_names = extract_statistical_features(pre_img)
    edge_feats, edge_names = extract_edge_features(pre_img)
    gabor_feats, gabor_names = extract_gabor_features(pre_img)
    region_feats, region_names = extract_region_features(pre_img)

    features = glcm_feats + lbp_feats + hu_feats + hist_feats + stat_feats + edge_feats + gabor_feats + region_feats
    expected_names = glcm_names + lbp_names + hu_names + hist_names + stat_names + edge_names + gabor_names + region_names
    
    if len(features) != len(feature_names):
        raise ValueError(
            f"Feature length mismatch. Expected {len(feature_names)}, got {len(features)}."
        )
    
    # Ensure feature order matches the training data
    if expected_names != feature_names:
        # Reorder features to match feature_names order
        feature_dict = dict(zip(expected_names, features))
        features = [feature_dict[name] for name in feature_names]

    df = pd.DataFrame([features], columns=feature_names)
    return df


def main():
    st.title("Brain Tumor Classification (CatBoost + SHAP)")
    st.markdown(
        "Upload an MRI brain image to classify tumor type, visualize the detected region, "
        "and inspect SHAP-based feature importance."
    )

    uploaded_file = st.file_uploader("Upload an MRI image", type=["png", "jpg", "jpeg"])

    if uploaded_file is None:
        st.info("Please upload an image to get started.")
        return

    # Save uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # Show original image
    file_bytes = np.asarray(bytearray(open(tmp_path, "rb").read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    st.subheader("Original Image")
    st.image(img_rgb, channels="RGB", width='stretch')

    # Load model and feature metadata
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file '{MODEL_PATH}' not found. Please run `python main.py` first to train the model."
        )
        return
    if not os.path.exists(FEATURES_CSV_PATH):
        st.error(
            f"Features file '{FEATURES_CSV_PATH}' not found. Please run `python main.py` first."
        )
        return

    model = load_trained_model()
    feature_names = load_feature_metadata()

    # Extract features
    st.subheader("Preprocessing & Feature Extraction")
    with st.spinner("Extracting features..."):
        X_instance = extract_features_for_uploaded_image(tmp_path, feature_names)
    st.success("Features extracted successfully.")

    # Predict
    proba = model.predict_proba(X_instance)[0]
    pred_idx = int(np.argmax(proba))
    pred_label = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else str(pred_idx)

    st.subheader("Prediction")
    st.write(f"**Predicted Tumor Type:** `{pred_label}`")

    # Confidence scores
    st.write("**Confidence Scores:**")
    conf_df = pd.DataFrame(
        {
            "class": CLASS_NAMES[: len(proba)],
            "probability": proba[: len(CLASS_NAMES)],
        }
    )
    st.dataframe(conf_df.style.format({"probability": "{:.4f}"}))

    # Tumor localization
    st.subheader("Tumor Localization")
    bbox, annotated_path = localize_tumor_on_image(tmp_path, predicted_label=pred_label)
    if annotated_path is not None and os.path.exists(annotated_path):
        ann_bgr = cv2.imread(annotated_path)
        ann_rgb = cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB)
        st.image(ann_rgb, channels="RGB", width='stretch', caption="Annotated Tumor Bounding Box")
    else:
        st.info("No tumor region detected or predicted as healthy.")

    # SHAP explanation - automatically generated after prediction
    st.subheader("SHAP Explanation for This Prediction")
    
    # Setup directories
    try:
        shap_output_dir = "explainability"
        os.makedirs(shap_output_dir, exist_ok=True)
        shap_instance_path = os.path.join(shap_output_dir, "shap_instance_bar.png")
    except Exception as e:
        st.error(f"❌ **ERROR: Directory setup failed**")
        st.code(f"Error: {str(e)}", language="python")
        st.info("✅ The prediction above is still valid.")
        return
    
    # Use CatBoost's built-in SHAP method (faster and more reliable)
    status_container = st.empty()
    with status_container.container():
        st.info("🔄 **Computing SHAP values using CatBoost's built-in method (this may take 5-15 seconds)...**")
    
    try:
        import gc
        import traceback
        
        # Convert X_instance to numpy array if it's a DataFrame
        if isinstance(X_instance, pd.DataFrame):
            X_array = X_instance.values[0]
        else:
            X_array = X_instance.values[0] if hasattr(X_instance, 'values') else X_instance
        
        # Compute SHAP explanation using CatBoost's method
        explanation = explain_prediction_catboost(
            model=model,
            X_instance=X_array,
            feature_names=feature_names,
            class_names=CLASS_NAMES,
        )
        
        if explanation is None:
            raise ValueError("SHAP explanation returned None")
        
        status_container.empty()
        st.success("✅ **SHAP values computed successfully!**")
        
        # Extract data from explanation
        sv = explanation["shap_values_array"]
        feature_names_display = explanation["feature_names"]
        base_value = explanation["expected_value"]
        
        # Create visualization
        with status_container.container():
            st.info("🔄 **Creating SHAP visualization...**")
        
        try:
            success = create_simple_shap_plot(sv, feature_names_display, base_value, shap_instance_path)
            gc.collect()
            
            if not success:
                raise ValueError("create_simple_shap_plot returned False")
            
            if not os.path.exists(shap_instance_path):
                raise FileNotFoundError(f"SHAP plot file not created at: {shap_instance_path}")
            
            status_container.empty()
            
            # Display results
            st.success("✅ **SHAP explanation generated successfully!**")
            st.image(shap_instance_path, caption="SHAP Bar Plot - Top Features Impacting Prediction", use_container_width=True)
            
            # Display interpretation
            st.markdown("**📊 Interpretation:**")
            st.markdown("""
            - **🔵 Blue bars (positive)**: Features that **increase** the probability of the predicted class
            - **🔴 Red bars (negative)**: Features that **decrease** the probability of the predicted class  
            - **Longer bars**: Features with **greater impact** on the prediction
            """)
            
            # Show top features as a table using explanation data
            top_features = explanation["top_contributing_features"][:10]
            
            shap_df = pd.DataFrame({
                'Feature': [feat["feature"] for feat in top_features],
                'SHAP Value': [feat["shap_value"] for feat in top_features],
                'Absolute Impact': [abs(feat["shap_value"]) for feat in top_features]
            })
            
            st.markdown("**📋 Top 10 Features by Impact:**")
            st.dataframe(shap_df.style.format({
                'SHAP Value': '{:.6f}',
                'Absolute Impact': '{:.6f}'
            }), use_container_width=True, height=400)
            
        except Exception as e:
            status_container.empty()
            st.error(f"❌ **ERROR: Failed to create SHAP visualization**")
            st.code(f"Error Type: {type(e).__name__}\nError Message: {str(e)}", language="python")
            with st.expander("🔍 View Full Error Details"):
                st.code(traceback.format_exc(), language="python")
            st.info("💡 The prediction above is still valid.")
            return
            
    except MemoryError as e:
        status_container.empty()
        st.error(f"❌ **ERROR: Out of memory during SHAP computation**")
        st.code(f"MemoryError: {str(e)}", language="python")
        st.info("💡 The prediction above is still valid. SHAP requires additional memory.")
        return
    except Exception as e:
        status_container.empty()
        st.error(f"❌ **ERROR: SHAP computation failed**")
        st.code(f"Error Type: {type(e).__name__}\nError Message: {str(e)}", language="python")
        with st.expander("🔍 View Full Error Details"):
            st.code(traceback.format_exc(), language="python")
        st.info("💡 The prediction above is still valid. SHAP explanation is supplementary.")
        return


if __name__ == "__main__":
    main()


