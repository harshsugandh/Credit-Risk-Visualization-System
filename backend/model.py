import os
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(__file__)

# Current Repo structure:
# CREDIT RISK VISUALIZATION SYSTEM/
#       credit.csv
#       backend/
#           model.py
#           saved_models/
#                  svm_pipeline.pkl
DATA_PATH = os.path.join(BASE_DIR, "..", "credit.csv")
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "svm_pipeline.pkl")

# Simple in-memory caches
_artifact = None
_raw_df = None
_boundary_cache = {}  # key: (grid_size, padding)


def get_artifact():
    """
    Loads trained artifact once and reuses it.
    """
    global _artifact
    if _artifact is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        _artifact = joblib.load(MODEL_PATH)
    return _artifact

def get_pipeline():
    """
    Returns the real prediction pipeline (scaler -> svm) from the artifact.
    """
    artifact = get_artifact()
    return artifact["model_pipeline"]


def get_pca():
    """
    Returns PCA object used only for visualization.
    """
    artifact = get_artifact()
    return artifact["pca_viz"]


def get_viz_svm():
    """
    Returns SVM trained in PCA space (used only for decision boundary visualization).
    """
    artifact = get_artifact()
    return artifact["svm_viz"]


def get_raw_df():
    """
    Loads credit.csv once and reuses it.
    """
    global _raw_df
    if _raw_df is None:
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(f"Dataset file not found: {DATA_PATH}")
        _raw_df = pd.read_csv(DATA_PATH)
    return _raw_df


# get scaler and svm from model_pipeline
def _get_step(pipeline, step_name):
    """
    Helper to fetch a pipeline step.
    """
    step = pipeline.named_steps.get(step_name)
    if step is not None:
        return step
    return None


def get_pca_scatter_data():
    """
    Returns:
      x_pca: numpy array (n, 2)
      y: numpy array (n,)

    This is used by the frontend scatter plot.
    """
    artifact = get_artifact()

    # use precomputed PCA points
    if "x_pca_all" in artifact and "y_all" in artifact:
        x_pca = artifact["x_pca_all"]
        y = artifact["y_all"]
        return (x_pca, y)
    raise ValueError("Could not find pca scatter data.")


def get_decision_boundary(grid_size: int = 200, padding: float = 0.5):
    """
    Builds a grid in PCA space and returns decision values.

    Returns:
      xs: 1D list for x-axis
      ys: 1D list for y-axis
      zz: 2D grid of decision_function values (grid_size x grid_size)

    The frontend can render this as a heatmap or contour plot.
    """
    key = (grid_size, padding)
    if key in _boundary_cache:
        return _boundary_cache[key]

    # Use visualization SVM trained in PCA space
    svm = get_viz_svm()

    x_pca, _ = get_pca_scatter_data()

    # Define plotting bounds from PCA points
    x_min, x_max = x_pca[:, 0].min() - padding, x_pca[:, 0].max() + padding
    y_min, y_max = x_pca[:, 1].min() - padding, x_pca[:, 1].max() + padding

    xs = np.linspace(x_min, x_max, grid_size)
    ys = np.linspace(y_min, y_max, grid_size)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()] # ravel() flattens the grid into a long list

    # Visualization SVM is trained on PCA-space features, so it can score PCA points directly
    if hasattr(svm, "decision_function"):
        zz = svm.decision_function(grid)
    else:
        # fallback if decision_function is unavailable
        zz = svm.predict(grid)

    # Because we flattened the grid earlier, now we reshape predictions 
    # back into grid form so plotting libraries can render it as heatmap/contour
    zz = zz.reshape(xx.shape)

    payload = (xs, ys, zz)
    _boundary_cache[key] = payload
    return payload


def predict_with_pca(input_df: pd.DataFrame):
    """
    Predicts the class AND returns the PCA coordinates for the same input point,
    so the frontend can plot it on the scatter chart.

    Returns:
      pred: int
      point_pca: [x, y]
    """
    pipeline = get_pipeline()

    pca = get_pca()
    preprocess = _get_step(pipeline, "scaler")

    if preprocess is None:
        raise ValueError("Could not find preprocessing step for prediction")

    # Predict using real pipeline (scaler -> svm) in full feature space
    pred = pipeline.predict(input_df)[0]

    # Compute PCA point for plotting (preprocess -> pca)
    x_pre = preprocess.transform(input_df)
    point_pca = pca.transform(x_pre)[0]

    return int(pred), [float(point_pca[0]), float(point_pca[1])]
