import os
from typing import List, Optional, Dict

import matplotlib.pyplot as plt
import numpy as np
import shap

from catboost import CatBoostClassifier, Pool


def load_model(model_path: str) -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(model_path)
    return model


def generate_global_explanations(
    model: CatBoostClassifier,
    X,
    feature_names: List[str],
    output_dir: str = "explainability",
    max_samples: int = 500,
) -> None:
    """
    Generate SHAP global explanation plots:
    - Summary plot
    - Bar plot
    - Waterfall plot for a single representative sample
    """
    os.makedirs(output_dir, exist_ok=True)

    # Optionally subsample for faster SHAP computation
    if X.shape[0] > max_samples:
        X_sample = X.sample(n=max_samples, random_state=42)
    else:
        X_sample = X

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For multi-class, shap_values can be a list (per class) or a 3D ndarray.
    # We collapse the class dimension via mean(|SHAP|) for global plots.
    if isinstance(shap_values, list):
        shap_values_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        sv_abs = np.abs(shap_values)
        if sv_abs.ndim == 3:
            # (n_samples, n_features, n_classes) -> mean over classes
            shap_values_abs = sv_abs.mean(axis=2)
        else:
            shap_values_abs = sv_abs

    # Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values_abs,
        X_sample,
        feature_names=feature_names,
        show=False,
    )
    summary_path = os.path.join(output_dir, "shap_summary.png")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200)
    plt.close()

    # Bar plot of mean |SHAP|
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values_abs,
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    bar_path = os.path.join(output_dir, "shap_bar.png")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=200)
    plt.close()

    # Waterfall plot for a single example (use first row)
    # For multi-class, choose SHAP values for the predicted class of that row.
    x_single = X_sample.iloc[[0]]  # keep as DataFrame for predict_proba
    proba_single = model.predict_proba(x_single)[0]
    pred_class = int(np.argmax(proba_single))

    if isinstance(shap_values, list):
        # List-of-classes API: pick shap values for predicted class, first row
        sv_single = shap_values[pred_class][0]
        if isinstance(explainer.expected_value, (list, np.ndarray)):
            base_value = explainer.expected_value[pred_class]
        else:
            base_value = explainer.expected_value
    else:
        # ndarray API: may be (n_samples, n_features, n_classes) or (n_samples, n_features)
        if shap_values.ndim == 3:
            sv_single = shap_values[0, :, pred_class]
            if isinstance(explainer.expected_value, (list, np.ndarray, np.generic)):
                # expected_value might be array-like per class
                try:
                    base_value = explainer.expected_value[pred_class]
                except Exception:
                    base_value = np.array(explainer.expected_value).ravel()[0]
            else:
                base_value = explainer.expected_value
        else:
            sv_single = shap_values[0]
            base_value = explainer.expected_value

    shap_obj = shap.Explanation(
        values=sv_single,
        base_values=base_value,
        data=x_single.iloc[0].values,
        feature_names=feature_names,
    )

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_obj, show=False, max_display=20)
    waterfall_path = os.path.join(output_dir, "shap_waterfall.png")
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=200)
    plt.close()

    print(f"Saved SHAP summary plot to {summary_path}")
    print(f"Saved SHAP bar plot to {bar_path}")
    print(f"Saved SHAP waterfall plot to {waterfall_path}")


def generate_instance_explanation_bar(
    model: CatBoostClassifier,
    x_instance,
    feature_names: List[str],
    output_path: str,
    explainer=None,
) -> bool:
    """
    Generate a SHAP bar plot for a single instance and save as PNG.
    Optimized for stability and speed to prevent server crashes.
    
    Returns:
        True if successful, False otherwise
    """
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Get prediction first
        proba = model.predict_proba(x_instance)[0]
        pred_class = int(np.argmax(proba))
        
        # Use provided explainer or create new one with optimized settings
        if explainer is None:
            try:
                # Use tree_path_dependent for faster computation
                explainer = shap.TreeExplainer(
                    model, 
                    feature_perturbation="tree_path_dependent",
                    model_output="probability"
                )
            except Exception as e:
                print(f"Error creating explainer: {e}, using default")
                explainer = shap.TreeExplainer(model)
        
        # Compute SHAP values - use the most efficient method
        try:
            # For single instance, use __call__ which is optimized
            shap_values = explainer(x_instance, check_additivity=False)
        except Exception as e:
            print(f"Error with explainer call: {e}, trying shap_values method")
            try:
                shap_values = explainer.shap_values(x_instance, check_additivity=False)
            except Exception as e2:
                print(f"Error with shap_values: {e2}")
                return False

        # Extract SHAP values for the predicted class
        sv = None
        base_value = None
        
        try:
            if isinstance(shap_values, list):
                # Multi-class: list of arrays
                if pred_class < len(shap_values):
                    sv = shap_values[pred_class]
                    if sv.ndim > 1:
                        sv = sv[0]  # Get first row
                else:
                    sv = shap_values[0]
                    if sv.ndim > 1:
                        sv = sv[0]
                
                # Get base value
                if isinstance(explainer.expected_value, (list, np.ndarray)):
                    if pred_class < len(explainer.expected_value):
                        base_value = float(explainer.expected_value[pred_class])
                    else:
                        base_value = float(explainer.expected_value[0])
                else:
                    base_value = float(explainer.expected_value) if explainer.expected_value is not None else 0.0
                    
            elif isinstance(shap_values, np.ndarray):
                if shap_values.ndim == 3:
                    # (n_samples, n_features, n_classes)
                    sv = shap_values[0, :, pred_class]
                    if isinstance(explainer.expected_value, (list, np.ndarray)):
                        base_value = float(explainer.expected_value[pred_class] if pred_class < len(explainer.expected_value) else explainer.expected_value[0])
                    else:
                        base_value = float(explainer.expected_value) if explainer.expected_value is not None else 0.0
                elif shap_values.ndim == 2:
                    # (n_samples, n_features)
                    sv = shap_values[0, :]
                    if isinstance(explainer.expected_value, (list, np.ndarray)):
                        base_value = float(explainer.expected_value[0] if len(explainer.expected_value) > 0 else 0.0)
                    else:
                        base_value = float(explainer.expected_value) if explainer.expected_value is not None else 0.0
                else:
                    # 1D
                    sv = shap_values.flatten()
                    base_value = float(explainer.expected_value) if explainer.expected_value is not None else 0.0
            else:
                print(f"Unexpected SHAP values type: {type(shap_values)}")
                return False
                
        except Exception as e:
            print(f"Error extracting SHAP values: {e}")
            return False

        # Ensure sv is 1D array of floats
        sv = np.array(sv, dtype=float).flatten()
        
        # Ensure feature_names and sv have same length
        if len(sv) != len(feature_names):
            min_len = min(len(sv), len(feature_names))
            sv = sv[:min_len]
            feature_names = feature_names[:min_len]

        # Create visualization - use simple plot for reliability
        return _create_simple_shap_plot(sv, feature_names, base_value, output_path)
        
    except Exception as e:
        print(f"Error generating SHAP plot: {e}")
        import traceback
        traceback.print_exc()
        return False


def explain_prediction_catboost(
    model: CatBoostClassifier,
    X_instance: np.ndarray,
    feature_names: List[str],
    class_names: List[str],
) -> Optional[Dict]:
    """
    Generate SHAP explanation for a single prediction using CatBoost's built-in SHAP.
    This is faster and more reliable than TreeExplainer.
    
    Returns:
        Dictionary with prediction, probabilities, and SHAP values, or None if failed.
    """
    try:
        # Ensure X_instance is 2D
        if X_instance.ndim == 1:
            X_sample = X_instance.reshape(1, -1)
        else:
            X_sample = X_instance
        
        # Get prediction and probabilities
        pred_proba = model.predict_proba(X_sample)[0]
        pred_class = int(model.predict(X_sample)[0])
        
        # Use CatBoost's built-in SHAP method (fast and reliable)
        try:
            shap_vals_full = model.get_feature_importance(
                data=Pool(X_sample),
                type="ShapValues",
            )
            shap_vals_full = np.array(shap_vals_full)
            
            # Shape is (n_samples, n_classes, n_features+1) - last column is expected value
            if shap_vals_full.ndim == 3:
                # Extract SHAP values for predicted class, drop expected value (last column)
                shap_vals = shap_vals_full[0, pred_class, :-1]
                expected_value = shap_vals_full[0, pred_class, -1]
            elif shap_vals_full.ndim == 2:
                # Fallback for binary case
                shap_vals = shap_vals_full[0, :-1]
                expected_value = shap_vals_full[0, -1]
            else:
                raise ValueError(f"Unexpected SHAP values shape: {shap_vals_full.shape}")
            
        except Exception as e:
            print(f"CatBoost SHAP failed: {e}, falling back to TreeExplainer")
            # Fallback to TreeExplainer
            explainer = shap.TreeExplainer(model)
            shap_vals_full = explainer.shap_values(X_sample)
            
            if isinstance(shap_vals_full, list):
                shap_vals = np.array(shap_vals_full[pred_class])
                if shap_vals.ndim > 1:
                    shap_vals = shap_vals[0]
            else:
                if shap_vals_full.ndim == 3:
                    shap_vals = shap_vals_full[0, :, pred_class]
                elif shap_vals_full.ndim == 2:
                    shap_vals = shap_vals_full[0, :]
                else:
                    shap_vals = shap_vals_full.flatten()
            
            expected_value = explainer.expected_value
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = expected_value[pred_class] if pred_class < len(expected_value) else expected_value[0]
            expected_value = float(expected_value) if expected_value is not None else 0.0
        
        # Ensure shap_vals is 1D and matches feature_names length
        shap_vals = np.array(shap_vals, dtype=float).flatten()
        if len(shap_vals) != len(feature_names):
            min_len = min(len(shap_vals), len(feature_names))
            shap_vals = shap_vals[:min_len]
            feature_names = feature_names[:min_len]
        
        # Create explanation dictionary
        explanation = {
            "predicted_class": class_names[pred_class] if pred_class < len(class_names) else str(pred_class),
            "predicted_class_idx": pred_class,
            "probabilities": {
                name: float(prob) for name, prob in zip(class_names, pred_proba)
            },
            "shap_values": {
                name: float(val) for name, val in zip(feature_names, shap_vals)
            },
            "shap_values_array": shap_vals,
            "feature_names": feature_names,
            "expected_value": float(expected_value) if isinstance(expected_value, (int, float, np.number)) else 0.0,
            "top_contributing_features": sorted(
                [
                    {"feature": name, "shap_value": float(val)}
                    for name, val in zip(feature_names, shap_vals)
                ],
                key=lambda x: abs(x["shap_value"]),
                reverse=True,
            )[:15],
        }
        
        return explanation
        
    except Exception as e:
        print(f"Error in explain_prediction_catboost: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_simple_shap_plot(shap_values, feature_names, base_value, output_path):
    """Create a simple, reliable bar plot for SHAP values."""
    try:
        # Get top features by absolute SHAP value
        abs_shap = np.abs(shap_values)
        n_display = min(15, len(shap_values))  # Top 15 or all if fewer
        top_indices = np.argsort(abs_shap)[-n_display:][::-1]
        
        top_features = [feature_names[i] for i in top_indices]
        top_values = shap_values[top_indices]
        
        # Create simple bar plot with better formatting
        fig, ax = plt.subplots(figsize=(10, max(6, n_display * 0.4)))
        
        # Color bars: red for negative, blue for positive
        colors = ['#ff4444' if v < 0 else '#4444ff' for v in top_values]
        
        # Create horizontal bar plot
        bars = ax.barh(range(len(top_features)), top_values, color=colors, alpha=0.7)
        
        # Customize axes
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features, fontsize=9)
        ax.set_xlabel('SHAP Value (impact on model output)', fontsize=11, fontweight='bold')
        ax.set_title(f'Top {n_display} Features by SHAP Value\n(Base Value: {base_value:.4f})', 
                    fontsize=12, fontweight='bold', pad=10)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, top_values)):
            width = bar.get_width()
            label_x = width + (0.01 * max(abs_shap) if abs(width) > 0.01 * max(abs_shap) else 0.01 * max(abs_shap))
            ax.text(label_x, i, f'{val:.4f}', va='center', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        return True
    except Exception as e:
        print(f"Error in simple SHAP plot: {e}")
        import traceback
        traceback.print_exc()
        try:
            plt.close()
        except:
            pass
        return False


