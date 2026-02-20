from fastapi import APIRouter, HTTPException
import pandas as pd
from schemas import CreditInput
from model import (
    get_pipeline,
    get_raw_df,
    get_pca_scatter_data,
    get_decision_boundary,
    predict_with_pca
)

# FastAPI's modular routing
# Reason: Specifically for Data Validation and OpenAPI spec (Swagger UI)
# In Flask: we need to manually parse JSON and validate fields
# In FastAPI: we can use Pydantic models and automatic type conversions/clear error responses
router = APIRouter()

# Optional
@router.get("/health")
def health_check():
    """
    Simple health endpoint to confirm API is running.
    """
    return {"status": "API running"}

# Optional or can add DEBUG flag here.
@router.get("/debug/steps")
def debug_pipeline_steps():
    """
    Dev-only helper: shows the step names inside saved sklearn pipeline.
    Useful to confirm names like: preprocess/preprocessor (sacaler), pca, svm/svc.
    """
    pipeline = get_pipeline()
    return {"steps": list(pipeline.named_steps.keys())}


@router.get("/data/raw")
def raw_dataset(limit: int = 200, offset: int = 0):
    """
    Returns raw dataset rows for table display in frontend.

    limit/offset supports pagination.
    """
    # Alternatively we can use cursor-based pagination if we have large number of records
    # will need some kind of indexing for cursor-based pg.
    df = get_raw_df()
    sliced = df.iloc[offset : offset + limit]

    return {
        "total": int(len(df)),
        "limit": int(limit),
        "offset": int(offset),
        "rows": sliced.to_dict(orient="records"), #orient="records" is JSON-friendly: list of objects.
    }


@router.get("/viz/pca")
def pca_scatter():
    """
    Returns PCA scatter points:
      [{x, y, label}, ...]
    """
    try:
        X_pca, y = get_pca_scatter_data()
        return {
            "points": [
                {"x": float(p[0]), "y": float(p[1]), "label": int(lbl)}
                for p, lbl in zip(X_pca, y)
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/viz/boundary")
def decision_boundary(grid_size: int = 200):
    """
    Returns decision boundary grid values in PCA space.

    Frontend can render as heatmap or contour:
      xs -> x-axis values
      ys -> y-axis values
      z  -> 2D grid (len(ys) x len(xs))
    """
    try:
        xs, ys, zz = get_decision_boundary(grid_size=grid_size)
        return {
            "xs": xs.tolist(),
            "ys": ys.tolist(),
            "z": zz.tolist(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict")
def predict(data: CreditInput):
    """
    Predicts credit risk for a single input row.

    Also returns PCA coordinates of the same point so the frontend can plot it.
    """
    try:
        payload = data.model_dump()
        input_df = pd.DataFrame([payload])

        pred, point_pca = predict_with_pca(input_df)

        return {
            "prediction": pred,
            "pca": {"x": point_pca[0], "y": point_pca[1]},
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
