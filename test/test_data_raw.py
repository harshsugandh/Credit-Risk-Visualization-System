from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_raw_data_pagination_basic():
    r1 = client.get("/data/raw", params={"limit": 5, "offset": 0})
    assert r1.status_code == 200
    b1 = r1.json()

    assert set(["total", "limit", "offset", "rows"]).issubset(b1.keys())
    assert b1["limit"] == 5
    assert b1["offset"] == 0
    assert isinstance(b1["rows"], list)
    assert len(b1["rows"]) <= 5

    r2 = client.get("/data/raw", params={"limit": 5, "offset": 5})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["offset"] == 5

    # If dataset has enough rows, first row of page 1 should differ from page 2
    if b1["rows"] and b2["rows"]:
        assert b1["rows"][0] != b2["rows"][0]