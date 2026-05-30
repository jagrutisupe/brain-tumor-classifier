import os
import pandas as pd

from src.preprocess import preprocess_image
from src.feature_extraction import extract_features_from_dataset, save_features
from src.train import train_catboost
from src.explain import generate_global_explanations


def ensure_directories():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs/predictions", exist_ok=True)
    os.makedirs("explainability", exist_ok=True)
    os.makedirs("results", exist_ok=True)


def main():
    ensure_directories()

    dataset_dir = "dataset"
    features_csv_path = os.path.join("outputs", "features.csv")
    model_path = os.path.join("models", "catboost_model.cbm")

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory '{dataset_dir}' not found. "
            "Please create it and place 'glioma', 'meningioma', 'pituitary', 'healthy' folders inside."
        )

    print("=== Extracting features from dataset ===")
    features_df = extract_features_from_dataset(dataset_dir)
    save_features(features_df, features_csv_path)
    print(f"Saved features to {features_csv_path}")

    print("=== Training CatBoost model ===")
    model, X, y, feature_names = train_catboost(features_csv_path, model_path)

    print("=== Generating SHAP explainability plots ===")
    generate_global_explanations(model, X, feature_names)
    print("Explainability plots saved to 'explainability/'")


if __name__ == "__main__":
    main()



