from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Iterator
from http.client import HTTPResponse

import pytest

from temi_pi.preview import BOUNDARY, PreviewServer

JPEG = b"\xff\xd8fake-frame\xff\xd9"


@pytest.fixture
def server() -> Iterator[PreviewServer]:
    preview = PreviewServer(0, "secret", lambda raw: JPEG)
    preview.start()
    yield preview
    preview.close()


def get(server: PreviewServer, path: str) -> HTTPResponse:
    return urllib.request.urlopen(f"http://127.0.0.1:{server.port}{path}", timeout=5)


def test_snapshot_needs_the_token(server: PreviewServer) -> None:
    with pytest.raises(urllib.error.HTTPError) as missing:
        get(server, "/frame.jpg")
    with pytest.raises(urllib.error.HTTPError) as wrong:
        get(server, "/frame.jpg?token=nope")

    assert missing.value.code == wrong.value.code == 403


def test_snapshot_returns_the_rendered_jpeg(server: PreviewServer) -> None:
    with get(server, "/frame.jpg?token=secret") as response:
        assert response.headers["Content-Type"] == "image/jpeg"
        assert response.read() == JPEG


def test_raw_snapshot_asks_for_the_frame_without_drawing() -> None:
    asked: list[bool] = []
    preview = PreviewServer(0, "secret", lambda raw: asked.append(raw) or JPEG)
    preview.start()
    try:
        for path in ("/frame.jpg?token=secret&raw=1", "/frame.jpg?token=secret"):
            with get(preview, path) as response:
                response.read()
    finally:
        preview.close()

    assert asked == [True, False]


def test_stream_sends_jpeg_parts(server: PreviewServer) -> None:
    with get(server, "/stream?token=secret") as response:
        assert response.headers["Content-Type"] == f"multipart/x-mixed-replace; boundary={BOUNDARY}"
        head = response.read(len(f"--{BOUNDARY}\r\n"))
        assert head == f"--{BOUNDARY}\r\n".encode()
        while response.readline() != b"\r\n":
            pass
        assert response.read(len(JPEG)) == JPEG


def test_page_embeds_the_stream_with_the_token(server: PreviewServer) -> None:
    with get(server, "/?token=secret") as response:
        assert b'src="/stream?token=secret"' in response.read()


def test_no_frame_yet_is_503() -> None:
    preview = PreviewServer(0, "secret", lambda raw: None)
    preview.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as error:
            get(preview, "/frame.jpg?token=secret")
        assert error.value.code == 503
    finally:
        preview.close()
