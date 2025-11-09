from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash
from joblib import load
from PIL import Image

APP_ROOT = Path(__file__).resolve().parent
MODELS_DIR = APP_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
IMAGE_MODEL_PATH = MODELS_DIR / "image_model.pt"  # optional CNN model
UPLOAD_DIR = (APP_ROOT / "data" / "uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Cleveland feature order used in training
FEATURES: List[str] = [
    "age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"
]

# Optional: try importing torch if installed
try:
    import torch
    from torchvision import transforms
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

app = Flask(__name__)
app.secret_key = os.environ.get("APP_SECRET_KEY", "dev-secret")  # for flash messages


def load_model():
    if not MODEL_PATH.exists():
        return None
    try:
        return load(MODEL_PATH)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None


def load_image_model():
    if not IMAGE_MODEL_PATH.exists() or not HAS_TORCH:
        return None
    try:
        model = torch.jit.load(str(IMAGE_MODEL_PATH)) if IMAGE_MODEL_PATH.suffix == ".pt" else torch.load(str(IMAGE_MODEL_PATH), map_location="cpu")
        model.eval()
        return model
    except Exception as e:
        print(f"Failed to load image model: {e}")
        return None


MODEL = load_model()
IMAGE_MODEL = load_image_model()
IMG_SIZE = 224
IMG_TX = None
if HAS_TORCH:
    IMG_TX = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@app.route("/", methods=["GET"]) 
def index():
    if MODEL is None:
        flash("Model not found. Run training first: python train.py")
    return render_template("index.html", features=FEATURES, result=None)


@app.route("/predict", methods=["POST"]) 
def predict():
    if MODEL is None:
        flash("Model not found. Run training first: python train.py")
        return redirect(url_for("index"))

    # Extract values from form; empty -> NaN to be imputed by pipeline
    values: Dict[str, Any] = {}
    for f in FEATURES:
        raw = request.form.get(f, "").strip()
        if raw == "" or raw.lower() == "unknown":
            values[f] = np.nan
        else:
            try:
                values[f] = float(raw)
            except ValueError:
                values[f] = np.nan

    X = pd.DataFrame([values], columns=FEATURES)

    try:
        if hasattr(MODEL, "predict_proba"):
            proba = MODEL.predict_proba(X)[0, 1]
            pred = int(proba >= 0.5)
        else:
            # Fallback to decision_function or predict
            if hasattr(MODEL, "decision_function"):
                score = MODEL.decision_function(X).ravel()[0]
                proba = 1 / (1 + np.exp(-score))
                pred = int(proba >= 0.5)
            else:
                pred = int(MODEL.predict(X)[0])
                proba = float(pred)
    except Exception as e:
        flash(f"Failed to score: {e}")
        return redirect(url_for("index"))

    model_name = None
    try:
        # If Pipeline, show inner estimator name
        model_name = type(getattr(MODEL, "named_steps", {}).get("model", MODEL)).__name__
    except Exception:
        model_name = type(MODEL).__name__

    result = {
        "prediction": pred,
        "probability": round(float(proba), 4),
        "model": model_name,
        "inputs": values,
    }
    return render_template("index.html", features=FEATURES, result=result)


# Image page
@app.route("/images", methods=["GET"]) 
def images_page():
    if IMAGE_MODEL is None:
        flash("Image model not found. Train it first or enable Torch dependencies.")
    return render_template("images.html", result=None)


@app.route("/images/predict", methods=["POST"]) 
def images_predict():
    if IMAGE_MODEL is None:
        flash("Image model not found. Train it first or enable Torch dependencies.")
        return redirect(url_for("images_page"))

    file = request.files.get("image")
    if not file or file.filename == "":
        flash("Please upload an image.")
        return redirect(url_for("images_page"))

    # Save and preprocess
    save_path = UPLOAD_DIR / file.filename
    file.save(save_path)
    try:
        img = Image.open(save_path).convert("RGB")
    except Exception as e:
        flash(f"Invalid image: {e}")
        return redirect(url_for("images_page"))

    if not HAS_TORCH or IMG_TX is None:
        flash("Torch not available for image inference. Install torch/torchvision.")
        return redirect(url_for("images_page"))

    with torch.no_grad():
        x = IMG_TX(img).unsqueeze(0)
        logits = IMAGE_MODEL(x)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())
        pred_prob = float(probs[pred_idx])

    # Map class index to label (placeholder)
    class_names = os.environ.get("IMAGE_CLASS_NAMES", "no_disease,disease").split(",")
    if pred_idx >= len(class_names):
        class_names = [*class_names, *[f"class_{i}" for i in range(len(class_names), pred_idx+1)]]
    label = class_names[pred_idx]

    result = {
        "label": label,
        "probability": round(pred_prob, 4),
        "filename": file.filename,
    }
    return render_template("images.html", result=result)


if __name__ == "__main__":
    # Run: & .\.venv\Scripts\python.exe app.py
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True)
