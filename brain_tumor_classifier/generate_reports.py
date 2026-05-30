"""
Generate evaluation reports (classification report, ROC curve, confusion matrix)
from an already trained model without retraining.
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from src.train import (
    load_features,
    generate_classification_report,
    generate_confusion_matrix,
    generate_roc_curve
)
from src.feature_extraction import CLASS_NAMES


def generate_reports_from_trained_model(
    features_csv_path: str = "outputs/features.csv",
    model_path: str = "models/catboost_model.cbm",
    test_size: float = 0.2,
    random_state: int = 42
):
    """
    Generate evaluation reports from an already trained model.
    
    Args:
        features_csv_path: Path to features CSV file
        model_path: Path to trained CatBoost model
        test_size: Test set size (should match training)
        random_state: Random seed (should match training)
    """
    # Check if files exist
    if not os.path.exists(features_csv_path):
        raise FileNotFoundError(f"Features file not found: {features_csv_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}. Please train the model first.")
    
    print("=== Loading features and model ===")
    
    # Load features
    X, y, feature_names = load_features(features_csv_path)
    
    # Encode labels
    label_to_idx = {cls: i for i, cls in enumerate(CLASS_NAMES)}
    y_encoded = y.map(label_to_idx)
    
    # Split data (using same random_state as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    
    print(f"Test set size: {len(X_test)} samples")
    
    # Load trained model
    model = CatBoostClassifier()
    model.load_model(model_path)
    print(f"Loaded model from {model_path}")
    
    # Make predictions
    print("=== Making predictions ===")
    y_pred = model.predict(X_test)
    y_pred = y_pred.astype(int).ravel()
    y_pred_proba = model.predict_proba(X_test)
    
    # Create results directory
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Generate reports
    print("\n=== Generating evaluation reports ===")
    generate_classification_report(y_test, y_pred, results_dir)
    generate_confusion_matrix(y_test, y_pred, results_dir)
    generate_roc_curve(y_test, y_pred_proba, results_dir)
    
    print(f"\n✅ All reports generated successfully in '{results_dir}/' directory!")
    print("   - classification_report.txt")
    print("   - confusion_matrix.png")
    print("   - roc_curve.png")


if __name__ == "__main__":
    generate_reports_from_trained_model()
