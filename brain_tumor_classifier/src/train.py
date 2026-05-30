# import os
# from typing import Tuple, List
# from datetime import datetime
# import logging

# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# import seaborn as sns
# from catboost import CatBoostClassifier
# from sklearn.metrics import (
#     accuracy_score, 
#     precision_recall_fscore_support,
#     classification_report,
#     confusion_matrix,
#     roc_curve,
#     auc,
#     roc_auc_score
# )
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import label_binarize

# from .feature_extraction import CLASS_NAMES

# # Set matplotlib backend for non-interactive environments
# plt.switch_backend("Agg")

# # Setup logging
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)


# def load_features(features_csv_path: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
#     df = pd.read_csv(features_csv_path)
#     # Exclude non-feature columns (filepath, label)
#     feature_cols = [c for c in df.columns if c not in ["filepath", "label"]]
#     X = df[feature_cols]
#     y = df["label"]
#     return X, y, feature_cols


# def train_catboost(
#     features_csv_path: str,
#     model_output_path: str,
#     test_size: float = 0.2,
#     random_state: int = 42,
# ):
#     X, y, feature_names = load_features(features_csv_path)

#     # Encode labels into ordered integers corresponding to CLASS_NAMES if possible
#     label_to_idx = {cls: i for i, cls in enumerate(CLASS_NAMES)}
#     y_encoded = y.map(label_to_idx)

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
#     )

#     model = CatBoostClassifier(
#         iterations=1000,
#         depth=8,
#         learning_rate=0.03,
#         loss_function="MultiClass",
#         eval_metric="Accuracy",
#         l2_leaf_reg=3,
#         border_count=128,
#         bagging_temperature=1,
#         random_strength=1,
#         verbose=100,  # Show progress every 100 iterations
#         random_seed=random_state,
#         early_stopping_rounds=50,
#     )

#     model.fit(X_train, y_train, eval_set=(X_test, y_test), verbose=False)

#     y_pred = model.predict(X_test)
#     # CatBoost returns shape (n_samples, 1) by default
#     y_pred = y_pred.astype(int).ravel()

#     # Get prediction probabilities for ROC curve
#     y_pred_proba = model.predict_proba(X_test)

#     acc = accuracy_score(y_test, y_pred)
#     precision, recall, f1, _ = precision_recall_fscore_support(
#         y_test, y_pred, average="weighted", zero_division=0
#     )

#     print("=== Evaluation Metrics ===")
#     print(f"Accuracy : {acc:.4f}")
#     print(f"Precision: {precision:.4f}")
#     print(f"Recall   : {recall:.4f}")
#     print(f"F1-score : {f1:.4f}")

#     os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
#     model.save_model(model_output_path)
#     print(f"Saved CatBoost model to {model_output_path}")

#     # Generate evaluation reports and visualizations
#     results_dir = "results"
#     os.makedirs(results_dir, exist_ok=True)
    
#     # Generate classification report
#     generate_classification_report(y_test, y_pred, results_dir)
    
#     # Generate confusion matrix
#     generate_confusion_matrix(y_test, y_pred, results_dir)
    
#     # Generate ROC curve
#     generate_roc_curve(y_test, y_pred_proba, results_dir)

#     return model, X, y_encoded, feature_names


# def generate_classification_report(y_test, y_pred, results_dir: str):
#     """Generate and save classification report to text file."""
#     try:
#         report = classification_report(
#             y_test, 
#             y_pred, 
#             target_names=CLASS_NAMES,
#             output_dict=False
#         )
        
#         report_path = os.path.join(results_dir, "classification_report.txt")
        
#         with open(report_path, "w") as f:
#             f.write("Classification Report:\n")
#             f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {logger.name} - INFO -\n")
#             f.write("=" * 80 + "\n\n")
#             f.write(report)
#             f.write("\n" + "=" * 80 + "\n")
        
#         logger.info(f"Saved classification report to {report_path}")
#         print(f"\nClassification report saved to {report_path}")
        
#     except Exception as e:
#         logger.error(f"Error generating classification report: {e}")
#         print(f"Warning: Could not generate classification report: {e}")


# def generate_confusion_matrix(y_test, y_pred, results_dir: str):
#     """Generate and save confusion matrix visualization."""
#     try:
#         cm = confusion_matrix(y_test, y_pred)
        
#         plt.figure(figsize=(10, 8))
#         sns.heatmap(
#             cm, 
#             annot=True, 
#             fmt='d', 
#             cmap='Blues',
#             xticklabels=CLASS_NAMES,
#             yticklabels=CLASS_NAMES,
#             cbar_kws={'label': 'Count'}
#         )
#         plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
#         plt.ylabel('True Label', fontsize=12, fontweight='bold')
#         plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
#         plt.tight_layout()
        
#         cm_path = os.path.join(results_dir, "confusion_matrix.png")
#         plt.savefig(cm_path, dpi=300, bbox_inches='tight')
#         plt.close()
        
#         logger.info(f"Saved confusion matrix to {cm_path}")
#         print(f"Confusion matrix saved to {cm_path}")
        
#     except Exception as e:
#         logger.error(f"Error generating confusion matrix: {e}")
#         print(f"Warning: Could not generate confusion matrix: {e}")
#         try:
#             plt.close()
#         except:
#             pass


# def generate_roc_curve(y_test, y_pred_proba, results_dir: str):
#     """Generate and save ROC curve for multi-class classification."""
#     try:
#         n_classes = len(CLASS_NAMES)
        
#         # Binarize the output for multi-class ROC
#         y_test_bin = label_binarize(y_test, classes=range(n_classes))
        
#         # Compute ROC curve and ROC area for each class
#         fpr = dict()
#         tpr = dict()
#         roc_auc = dict()
        
#         for i in range(n_classes):
#             fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
#             roc_auc[i] = auc(fpr[i], tpr[i])
        
#         # Compute micro-average ROC curve and ROC area
#         fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_pred_proba.ravel())
#         roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
#         # Compute macro-average ROC curve and ROC area
#         all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
#         mean_tpr = np.zeros_like(all_fpr)
#         for i in range(n_classes):
#             mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
#         mean_tpr /= n_classes
#         fpr["macro"] = all_fpr
#         tpr["macro"] = mean_tpr
#         roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
        
#         # Plot ROC curves
#         plt.figure(figsize=(12, 10))
        
#         # Plot micro-average ROC curve
#         plt.plot(
#             fpr["micro"], 
#             tpr["micro"],
#             label=f'Micro-average ROC (AUC = {roc_auc["micro"]:.2f})',
#             color='deeppink', 
#             linestyle='--', 
#             linewidth=2
#         )
        
#         # Plot macro-average ROC curve
#         plt.plot(
#             fpr["macro"], 
#             tpr["macro"],
#             label=f'Macro-average ROC (AUC = {roc_auc["macro"]:.2f})',
#             color='navy', 
#             linestyle='--', 
#             linewidth=2
#         )
        
#         # Plot ROC curve for each class
#         colors = ['aqua', 'darkorange', 'cornflowerblue', 'red']
#         for i, class_name in enumerate(CLASS_NAMES):
#             plt.plot(
#                 fpr[i], 
#                 tpr[i], 
#                 color=colors[i % len(colors)],
#                 label=f'{class_name} (AUC = {roc_auc[i]:.2f})',
#                 linewidth=2
#             )
        
#         plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
#         plt.xlim([0.0, 1.0])
#         plt.ylim([0.0, 1.05])
#         plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
#         plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
#         plt.title('Multi-class ROC Curve', fontsize=16, fontweight='bold', pad=20)
#         plt.legend(loc="lower right", fontsize=10)
#         plt.grid(alpha=0.3)
#         plt.tight_layout()
        
#         roc_path = os.path.join(results_dir, "roc_curve.png")
#         plt.savefig(roc_path, dpi=300, bbox_inches='tight')
#         plt.close()
        
#         logger.info(f"Saved ROC curve to {roc_path}")
#         print(f"ROC curve saved to {roc_path}")
        
#     except Exception as e:
#         logger.error(f"Error generating ROC curve: {e}")
#         print(f"Warning: Could not generate ROC curve: {e}")
#         try:
#             plt.close()
#         except:
#             pass

"""
CatBoost model training with hyperparameter tuning, cross-validation,
and class imbalance handling.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .config import CONFIG
from .utils_logging import get_logger

logger = get_logger(__name__)


def calculate_class_weights(y: pd.Series) -> Dict:
    """Calculate class weights for imbalanced data."""
    from sklearn.preprocessing import LabelEncoder
    
    # Encode string labels to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    unique, counts = np.unique(y_encoded, return_counts=True)
    total = len(y_encoded)
    n_classes = len(unique)
    
    weights = {}
    for label, count in zip(unique, counts):
        weights[int(label)] = total / (n_classes * count)
    
    logger.info("Class weights: %s", weights)
    return weights


def train_catboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: Dict[int, float],
) -> tuple[CatBoostClassifier, StandardScaler]:
    """
    Train CatBoost model with optional SMOTE and early stopping.
    
    Returns:
        (trained_model, scaler)
    """
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Hyperparameter grid
    param_grid = {
        "iterations": [100, 200],
        "learning_rate": [0.05, 0.1],
        "depth": [4, 6, 8],
        "l2_leaf_reg": [1, 3, 5],
    }
    
    # Base model
    base_model = CatBoostClassifier(
        loss_function="MultiClass",
        verbose=False,
        random_seed=42,
        class_weights=class_weights,
        early_stopping_rounds=20,
    )
    
    # Grid search with cross-validation
    logger.info("Starting hyperparameter tuning with GridSearchCV...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
    )
    
    grid_search.fit(X_train_scaled, y_train)
    
    logger.info("Best parameters: %s", grid_search.best_params_)
    logger.info("Best CV score: %.4f", grid_search.best_score_)
    
    # Train final model with best parameters
    best_model = CatBoostClassifier(
        **grid_search.best_params_,
        loss_function="MultiClass",
        verbose=False,
        random_seed=42,
        class_weights=class_weights,
        early_stopping_rounds=20,
    )
    
    logger.info("Training final model...")
    best_model.fit(
        X_train_scaled,
        y_train,
        eval_set=(X_val_scaled, y_val),
        verbose=False,
    )
    
    return best_model, scaler


def run_training() -> None:
    """Main training pipeline."""
    paths = CONFIG.paths
    train_config = CONFIG.training
    
    # Ensure output directory exists
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    
    # Load selected features
    logger.info("Loading selected features from %s", paths.selected_features_csv)
    df = pd.read_csv(paths.selected_features_csv)
    
    # Load selected feature names
    with open(paths.selected_feature_names_pkl, "rb") as f:
        selected_feature_names = pickle.load(f)
    
    logger.info(
        "Loaded %d samples with %d selected features",
        df.shape[0],
        len(selected_feature_names),
    )
    
    # Separate features and labels
    X = df[selected_feature_names].values
    y_raw = df["class_label"].values
    
    # Encode string labels to integers
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = le.classes_.tolist()
    
    logger.info("Class mapping: %s", dict(zip(class_names, range(len(class_names)))))
    
    # Train-validation-test split (70-15-15, stratified)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=train_config.test_size,
        random_state=42,
        stratify=y,
    )
    
    val_size = train_config.test_size / (1 - train_config.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_size,
        random_state=42,
        stratify=y_temp,
    )
    
    logger.info(
        "Train: %d, Validation: %d, Test: %d",
        len(X_train),
        len(X_val),
        len(X_test),
    )
    
    # Calculate class weights
    class_weights = calculate_class_weights(pd.Series(y_train))
    
    # Train model
    model, scaler = train_catboost_model(
        X_train,
        y_train,
        X_val,
        y_val,
        class_weights,
    )
    
    # Evaluate on test set
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    
    logger.info("Test Set Performance:")
    logger.info("  Accuracy: %.4f", accuracy)
    logger.info("  Precision: %.4f", precision)
    logger.info("  Recall: %.4f", recall)
    logger.info("  F1-Score: %.4f", f1)
    
    # Classification report
    logger.info("\nClassification Report:")
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=class_names))
    
    # Save model and scaler
    logger.info("Saving model to %s", paths.catboost_model_path)
    model.save_model(str(paths.catboost_model_path))
    
    logger.info("Saving scaler to %s", paths.scaler_path)
    with open(paths.scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    
    # Save model metadata (including feature names)
    # Note: LabelEncoder can't be pickled, so save class mapping instead
    metadata = {
        "selected_feature_names": selected_feature_names,
        "class_weights": class_weights,
        "n_features": len(selected_feature_names),
        "n_classes": len(np.unique(y)),
        "test_accuracy": float(accuracy),
        "test_precision": float(precision),
        "test_recall": float(recall),
        "test_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "class_labels": sorted(np.unique(y).tolist()),
        "class_names": class_names.tolist() if hasattr(class_names, 'tolist') else list(class_names),
        "label_mapping": {int(i): name for i, name in enumerate(class_names)},
    }
    
    logger.info("Saving model metadata to %s", paths.model_metadata_path)
    with open(paths.model_metadata_path, "wb") as f:
        pickle.dump(metadata, f)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    run_training()
