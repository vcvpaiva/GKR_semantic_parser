import pytest

pytest.importorskip("flask")

from gkr.web import create_app  # noqa: E402


def test_web_demo(converter):
    client = create_app(converter).test_client()
    assert client.get("/").status_code == 200
    r = client.post("/", data={"sentence": "The dog is not eating the food"})
    assert r.status_code == 200 and b"eat_5" in r.data and b"data:image/png" in r.data
    r = client.post("/", data={"sentence": "<script>"})
    assert b"Please enter only letters" in r.data


def test_request_boundaries(converter):
    from io import BytesIO
    client = create_app(converter).test_client()
    response = client.post("/", data={"sentence": "First.\rSecond."})
    assert b"Please enter only letters" in response.data
    response = client.post("/batch", data={"file": (BytesIO(b"Sentence.\n" * 501), "batch.txt")})
    assert b"at most 500" in response.data
    response = client.post("/batch", data={"file": (BytesIO(b"x" * 2**20), "batch.txt")})
    assert response.status_code == 413
