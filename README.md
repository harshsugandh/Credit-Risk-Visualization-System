# Credit Risk Visualization System
A full-stack web app that trains an SVM model to predict credit solvency (good/bad credit rank) and visualizes the model decision boundary in 2D after PCA.

---

## Architecture

### High-level components
1. **Training script (offline, one-time or occasional)**
   - Loads `credit.csv`
   - Splits train/test (80/20, stratified, `random_state=42`). Fixed seed for random_state to get the same accuracy every time.
   - Trains a **prediction pipeline**: `StandardScaler -> SVC(RBF)`
   - Trains a separate **visualization SVM** in PCA space for boundary plotting
   - Precomputes PCA scatter coordinates for the entire dataset
   - Saves a single artifact: `backend/saved_models/svm_pipeline.pkl`

2. **Backend API (FastAPI)**
   - Loads the saved artifact once (in-memory cache)
   - Exposes endpoints for:
     - Raw dataset (paged)
     - PCA scatter points
     - Decision boundary grid
     - Prediction for a new applicant, plus PCA coordinates for plotting

3. **Frontend UI (React)**
   - Fetches:
     - `/viz/pca` for scatter points
     - `/viz/boundary` for decision values grid (heatmap)
     - `/data/raw` for the paginated table
     - `/predict` for the prediction and plotting a new point
   - Renders:
     - Plotly heatmap + scatter plot
     - Prediction form
     - Paginated table


### Data flow
1. **Train and save model**
Training model with credit.csv
  - load into pandas
  - split train/test (stratified)
  - model_pipeline: StandardScaler - SVC(RBF)
  - fit model_pipeline on X_train, y_train
  - pca_viz: PCA(n_components=2) fit on scaled X_train
  - svm_viz: SVC(RBF) fit on X_train_pca, y_train
  - x_pca_all = pca_viz.transform(scaler.transform(X_all))
  - save artifact (model_pipeline, pca_viz, svm_viz, x_pca_all, y_all)

2. **Visualization**
React app
  - GET /viz/pca
     - backend returns precomputed PCA points + labels
  - GET /viz/boundary?grid_size=200
     - backend builds PCA grid
     - svm_viz.decision_function(grid)
     - returns xs, ys, z (2D list)
  - UI renders heatmap + scatter on top

3. **Predict a new applicant**
User submits form
  - POST /predict (validated by Pydantic CreditInput schema)
  - backend:
       pred = model_pipeline.predict(input_df)
       point_pca = pca_viz.transform(scaler.transform(input_df))
  - UI:
       shows predicted label
       plots the new point on the PCA chart

---

## API endpoints

Base URL is configured in the frontend via `VITE_API_BASE`.

- `GET /health`
  - Simple health check
- `GET /data/raw?limit=200&offset=0`
  - Returns `{ total, limit, offset, rows: [...] }`
- `GET /viz/pca`
  - Returns `{ points: [{x, y, label}, ...] }`
- `GET /viz/boundary?grid_size=200`
  - Returns `{ xs: [...], ys: [...], z: [[...], ...] }`
- `POST /predict`
  - Body: JSON matching `CreditInput` (20 numeric fields)
  - Returns `{ prediction: 0|1, pca: { x, y } }`

---

## Setup instructions

### Prerequisites
- Python 3.10+ recommended
- Node.js 18+ recommended
- `credit.csv` dataset

### 1. Backend setup
From repo root:
# create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# install dependencies
```bash
pip install -r requirements.txt
```
or install them manually:
-fastapi
-uvicorn[standard]
-pandas
-numpy
-scikit-learn
-joblib
-pydantic

### 2. Train the model artifact
This must be done to create:
`backend/saved_models/svm_pipeline.pkl`
```bash
python scripts/inspect_and_train.py
```

### 3. Start the backend API
From main directory, go to backend:
```bash
cd backend
```
From /backend (with venv activated):
```bash
uvicorn main:app --reload --port 8000
```

Confirm:
- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/docs (Swagger UI)

### 4. Frontend setup
From `frontend/`:
```bash
npm install
```
Create `frontend/.env`:
```bash
VITE_API_BASE=http://127.0.0.1:8000
```
Start the dev server:
```bash
npm run dev
```
Open the URL Vite prints (commonly http://localhost:5173).

---

## How to run and use the application

1. Start backend (port 8000)
2. Start frontend (port 5173)
3. In the UI:
   - **Visualization panel** loads PCA scatter points and overlays the SVM decision boundary heatmap
   - **Prediction form**: fill all 20 fields, click **Predict**
     - You will see the predicted class (0 = high risk, 1 = low risk)
     - The point will be plotted as an “x” marker on the PCA chart
   - **Data Inspection panel**: use Prev/Next to page through raw dataset rows

---

## Hyperparameter justification (C and γ)
The training script uses:
- **Kernel**: RBF (non-linear boundary)
- **C = 1.0** (default)
- **gamma = "scale"** (data-dependent default)

Reasoning:
- **C controls margin vs misclassification trade-off**  
  - Smaller C increases regularization, allowing more training errors but producing smoother boundaries (higher bias, lower variance).  
  - Larger C reduces regularization, trying to classify training points more strictly, which can overfit (lower bias, higher variance).  
  - **C=1.0** is a reasonable baseline for many tabular datasets and helps avoid obvious overfitting without heavy tuning.

- **gamma controls how “local” each point’s influence is under the RBF kernel**  
  - Higher gamma can create very wiggly decision regions (overfitting).  
  - Lower gamma yields smoother, broader influence (risk of underfitting).  
  - **gamma="scale"** sets gamma based on feature variance and number of features, usually providing a stable starting point.


---

## Testing (Backend Sanity Checks)

The backend includes automated tests using pytest and FastAPI’s TestClient to verify API behavior, response structure, and basic input validation.
Tests are located in the root-level `tests/` directory.

### What is tested
1. API Smoke Tests
   - `GET /health` returns 200 and status payload
   - `GET /debug/steps` confirms model artifact is loaded correctly

2. Raw Dataset Endpoint
   - Pagination (`limit`, `offset`) works correctly
   - Response structure includes `{ total, limit, offset, rows }`
   - Different offsets return different slices of data

3. Visualization Endpoints
   - `GET /viz/pca` returns `{ points: [{x, y, label}, ...] }`
   - `GET /viz/boundary?grid_size=200` returns:
     - `xs` array
     - `ys` array
     - `z` 2D grid (decision function values)

4. Prediction Endpoint
   - Valid payload returns:
     `{ prediction: 0|1, pca: { x, y } }`
   - Missing or invalid fields return 422 validation errors (Pydantic schema validation)

---

## How to run tests
From repo root (with venv activated) run:
```bash
pip install -r requirements-dev.txt
```
or install them manually:
```bash
pip install pytest httpx
```

Go to /test directory:
```bash
cd test
```
run pytest:
```bash
pytest
```
