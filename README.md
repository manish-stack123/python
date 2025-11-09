# Advanced Ensemble and Blending Frameworks for Cardiovascular Disease Prediction

This project trains multiple models and advanced ensembles to predict heart disease from a public dataset and evaluates them.

What you get
- Base models: Logistic Regression, Random Forest, XGBoost, LightGBM (the last two used if available)
- Ensembles: simple mean blend and Stacking (meta-learner = Logistic Regression)
- Metrics: ROC-AUC, Accuracy, F1, Precision, Recall
- Artifacts: best model saved to `models/best_model.pkl`

Data
- Uses the UCI Cleveland Heart Disease dataset:
  https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
- The script will download/read it automatically on first run and cache a copy at `data/heart_cleveland.csv`.

Quickstart (Windows PowerShell)

1) Create venv and install deps

```powershell
# from the project folder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Train and evaluate

```powershell
python train.py --seed 42 --test-size 0.2
```

3) Train the image model (optional, for image-based prediction)

```powershell
# this generates a synthetic chest X-ray dataset and trains a ResNet18 CNN
python train_image_model.py --epochs 5 --batch-size 16
# outputs: models/image_model.pt, models/image_model_metadata.json
```

4) Run the web app (form UI + image upload UI)

```powershell
# this starts a local server on http://127.0.0.1:5000
python app.py
```

- Navigate to http://127.0.0.1:5000 for form-based prediction
- Navigate to http://127.0.0.1:5000/images for image upload

5) Outputs
- Console shows a metrics table. A copy is saved to `models/metrics.json`.
- The best-performing tabular model by ROC-AUC is saved to `models/best_model.pkl`.
- Image model saved to `models/image_model.pt` (TorchScript).

Notes
- If XGBoost or LightGBM wheels are unavailable on your platform, the script will skip them and continue.
- You can re-run with different seeds/test sizes; the dataset is small so training is fast.
- Image model uses synthetic data by default; replace with real NIH Chest X-ray dataset for production.
- The Flask server is for local development only; do not expose directly to the internet.
