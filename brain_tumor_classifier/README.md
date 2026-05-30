## Brain Tumor Classification with CatBoost and SHAP

This project implements an end-to-end **brain tumor classification pipeline** using:

- **Classical image features** (GLCM/Haralick, LBP, Hu Moments, Histograms)
- **CatBoostClassifier** for robust tabular learning
- **SHAP** for model explainability
- **OpenCV-based tumor localization** (bounding box on suspected tumor)
- **Streamlit UI** for interactive prediction and visualization

The model classifies MRI brain images into **four classes**:

- `glioma`
- `meningioma`
- `pituitary`
- `healthy`

The project is designed to be **simple, reproducible, and fully local**.

---

## Dataset Structure

Place your dataset under the `dataset/` folder with the following structure:

```text
dataset/
 ├── glioma/
 ├── meningioma/
 ├── pituitary/
 └── healthy/
```

Each subfolder should contain MRI images in **JPEG/PNG** format.

---

## Installation

1. **Create and activate a virtual environment** (recommended).

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

Make sure you are in the root directory of the project (`brain_tumor_classifier/`) when running this command.

---

## Running the End-to-End Training Pipeline

Once your dataset is in place, run:

```bash
python main.py
```

`main.py` will:

- Load all images from `dataset/`
- **Preprocess** them (resize, grayscale, CLAHE, Gaussian blur, normalization)
- **Extract features** (GLCM/Haralick, LBP, Hu Moments, histogram)
- Save features to `outputs/features.csv`
- Train a **CatBoostClassifier**
- Print **accuracy, precision, recall, F1-score**
- Save the trained model to `models/catboost_model.cbm`
- Generate **SHAP explainability plots** and save them to `explainability/`

---

## Running the Streamlit UI

Launch the interactive UI with:

```bash
streamlit run src/ui.py
```

Features of the UI:

- Upload an **MRI image**
- View the **original image**
- Run the **same preprocessing pipeline** as training
- **Extract features** and load the **pretrained CatBoost model**
- Predict **tumor type** with **confidence scores**
- Run tumor **localization** and display an image with a **bounding box** if a tumor is detected
- Show a **SHAP bar plot** explaining the single prediction
- Save annotated prediction images to `outputs/predictions/`

---

## How Tumor Localization Works

Tumor localization is based on **traditional image processing**:

- The uploaded image is first **preprocessed**:
  - Resized to \(224 \times 224\)
  - Converted to **grayscale**
  - Enhanced using **CLAHE** (Contrast Limited Adaptive Histogram Equalization)
  - Smoothed with **Gaussian Blur** for noise reduction
- A **threshold** is applied to the enhanced image to highlight **bright regions**
- **Contours** are detected using OpenCV, and the **largest bright region** is assumed to be the possible tumor
- A **bounding box** `(x, y, w, h)` is drawn around this region
- If the predicted class is `healthy`, no bounding box is drawn and no tumor is reported

All annotated prediction images are saved into:

- `outputs/predictions/`

---

## How SHAP Interpretability Works

To understand **why** the CatBoost model makes a particular prediction, we use **SHAP (SHapley Additive exPlanations)**:

- `src/explain.py`:
  - Loads the trained **CatBoost model**
  - Wraps it with `shap.TreeExplainer`
  - Computes SHAP values for the feature dataset
  - Generates:
    - **SHAP summary plot** (global feature importance distribution)
    - **SHAP bar plot** (mean absolute SHAP values per feature)
    - **SHAP waterfall plot** (detailed explanation for a single sample)
  - Saves plots under `explainability/`

- `src/ui.py`:
  - For each uploaded image, computes SHAP values for that **single instance**
  - Generates a **SHAP bar plot** showing which features contributed most to the predicted class
  - Displays the bar plot inside the Streamlit UI

This combination makes the model more **transparent** and helps you reason about the learned patterns.

---

## Project Structure

```text
brain_tumor_classifier/
│── dataset/              <-- place the 4 class folders here
│── models/
│── outputs/
│   └── predictions/
│── explainability/
│── src/
│   ├── preprocess.py
│   ├── feature_extraction.py
│   ├── train.py
│   ├── explain.py
│   ├── localize.py
│   └── ui.py
│── main.py
│── README.md
│── requirements.txt
```

Once everything is set up, you can:

- **Train** the model: `python main.py`
- **Run** the UI: `streamlit run src/ui.py`

Make sure your dataset is correctly placed under `dataset/` before running either command.




