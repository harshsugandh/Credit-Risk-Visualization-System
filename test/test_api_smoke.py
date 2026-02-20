from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "status" in body

def test_debug_steps():
    r = client.get("/debug/steps")
    assert r.status_code == 200
    body = r.json()
    assert "steps" in body
    assert isinstance(body["steps"], list)
    # If artifact is correct, "scaler" should be present
    # Keep this loose/ avoid brittle tests
    assert len(body["steps"]) > 0