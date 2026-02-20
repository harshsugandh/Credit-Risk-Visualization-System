from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_pca_points_schema():
    r = client.get("/viz/pca")
    assert r.status_code == 200
    body = r.json()
    assert "points" in body
    pts = body["points"]
    assert isinstance(pts, list)
    assert len(pts) > 0

    p0 = pts[0]
    assert set(["x", "y", "label"]).issubset(p0.keys())
    assert isinstance(p0["x"], (int, float))
    assert isinstance(p0["y"], (int, float))
    assert isinstance(p0["label"], int)

def test_boundary_shapes():
    grid_size = 50
    r = client.get("/viz/boundary", params={"grid_size": grid_size})
    assert r.status_code == 200
    body = r.json()

    xs, ys, z = body["xs"], body["ys"], body["z"]
    assert len(xs) == grid_size
    assert len(ys) == grid_size
    assert len(z) == grid_size
    assert all(len(row) == grid_size for row in z)

    # numeric check on a sample
    assert isinstance(z[0][0], (int, float))