"""Upload and download size guards: the cap must hold when the client does not
declare a size, and an oversized download must be refused rather than cut short.

Before these fixes /api/uploads trusted the client's content-length header, so a
chunked upload with no header (or a lying one) was buffered in full before the
PDF size check rejected it, and a local PDF was read into memory in full before
the same check.
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from researchreadernerd import paper as paper_mod
from researchreadernerd import web as web_mod
from researchreadernerd.storage import LocalStorage
from researchreadernerd.web import create_app

PDF_START = b"%PDF-1.4\n"


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(LocalStorage(tmp_path / "reports")))


class _CountingRequest:
    """A request whose body arrives in chunks with no content-length header."""

    def __init__(self, total, chunk=1024):
        self.headers = {}
        self._left = total
        self._chunk = chunk
        self.consumed = 0

    async def stream(self):
        while self._left > 0:
            take = min(self._chunk, self._left)
            self._left -= take
            self.consumed += take
            yield b"a" * take


# ---- the upload cap does not depend on the client's header ----

def test_an_upload_over_the_cap_is_rejected_without_a_content_length(monkeypatch):
    monkeypatch.setattr(web_mod, "MAX_PDF_BYTES", 4096)
    response = TestClient(create_app(LocalStorage("/tmp"))).post(
        "/api/uploads", content=PDF_START + b"a" * 100_000,
        headers={"content-type": "application/pdf", "transfer-encoding": "chunked"},
    )
    assert response.status_code == 413


def test_the_upload_cap_names_the_limit(monkeypatch):
    monkeypatch.setattr(web_mod, "MAX_PDF_BYTES", 4096)
    response = TestClient(create_app(LocalStorage("/tmp"))).post(
        "/api/uploads", content=PDF_START + b"a" * 100_000,
        headers={"content-type": "application/pdf"},
    )
    assert "larger than" in response.json()["detail"]


def test_the_upload_read_stops_at_the_cap(monkeypatch):
    """A body far over the cap must not be consumed in full."""
    import asyncio

    monkeypatch.setattr(web_mod, "MAX_PDF_BYTES", 4096)
    app = create_app(LocalStorage("/tmp"))
    endpoint = None
    for route in app.routes:
        if getattr(route, "path", None) == "/api/uploads":
            endpoint = route.endpoint
    assert endpoint is not None
    fake = _CountingRequest(10_000_000, chunk=1024)
    with pytest.raises(Exception) as caught:
        asyncio.run(endpoint(fake, filename="big.pdf"))
    assert getattr(caught.value, "status_code", None) == 413
    assert fake.consumed <= 4096 + 1024
    assert fake.consumed < 10_000_000


def test_an_upload_exactly_at_the_cap_is_accepted(monkeypatch, tmp_path):
    monkeypatch.setattr(web_mod, "MAX_PDF_BYTES", 4096)
    body = PDF_START + b"a" * (4096 - len(PDF_START))
    client = TestClient(create_app(LocalStorage(tmp_path / "reports")))
    response = client.post("/api/uploads", content=body, headers={"content-type": "application/pdf"})
    assert response.status_code == 200
    assert response.json()["bytes"] == 4096


def test_an_upload_under_the_cap_is_accepted(client):
    body = PDF_START + b"a" * 40
    response = client.post("/api/uploads", content=body, headers={"content-type": "application/pdf"})
    assert response.status_code == 200
    assert response.json()["bytes"] == len(body)


def test_an_upload_that_is_not_a_pdf_is_still_rejected(client):
    response = client.post("/api/uploads", content=b"notes, not a paper", headers={"content-type": "application/pdf"})
    assert response.status_code == 400
    assert "not a PDF" in response.json()["detail"]


def test_an_empty_upload_is_rejected(client):
    response = client.post("/api/uploads", content=b"", headers={"content-type": "application/pdf"})
    assert response.status_code == 400


def test_a_declared_oversize_header_is_still_rejected_immediately(monkeypatch):
    monkeypatch.setattr(web_mod, "MAX_PDF_BYTES", 4096)
    client = TestClient(create_app(LocalStorage("/tmp")))
    response = client.post(
        "/api/uploads", content=b"x", headers={"content-type": "application/pdf", "content-length": "999999"},
    )
    assert response.status_code == 413


# ---- a local file over the cap is not read first ----

def test_a_local_pdf_over_the_cap_is_rejected_before_it_is_read(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_mod, "MAX_PDF_BYTES", 1024)
    path = tmp_path / "big.pdf"
    path.write_bytes(PDF_START + b"a" * 4096)

    def boom(self):
        raise AssertionError("the file should not be read once its size is over the cap")

    monkeypatch.setattr(paper_mod.Path, "read_bytes", boom, raising=False)
    with pytest.raises(paper_mod.PaperError) as caught:
        paper_mod.load_paper(str(path))
    assert "larger than" in str(caught.value)


def test_a_local_pdf_under_the_cap_still_loads(tmp_path):
    path = tmp_path / "small.pdf"
    path.write_bytes(PDF_START + b"a" * 10)
    assert paper_mod.load_paper(str(path)).pdf.startswith(PDF_START)


# ---- an oversized download is refused, not truncated ----

def test_a_download_over_the_cap_says_it_was_not_downloaded_in_full(monkeypatch):
    class _Response:
        def raise_for_status(self):
            return None
        def iter_bytes(self):
            yield PDF_START + b"a" * 4000

    class _Stream:
        def __enter__(self):
            return _Response()
        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(paper_mod, "MAX_PDF_BYTES", 1024)
    monkeypatch.setattr(paper_mod.httpx2, "stream", lambda *a, **k: _Stream())
    with pytest.raises(paper_mod.PaperError) as caught:
        paper_mod.load_paper("2401.01234")
    assert "not downloaded in full" in str(caught.value)
