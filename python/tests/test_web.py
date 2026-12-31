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
