import io
import tarfile

import pytest

from liver_tumor import download


class Response(io.BytesIO):
    status = 206


def test_range_index_skips_unlabeled_payload_and_preserves_offsets(monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, value in [("Task03_Liver/imagesTr/liver_0.nii.gz", b"image"),
                            ("Task03_Liver/labelsTr/liver_0.nii.gz", b"mask"),
                            ("Task03_Liver/imagesTs/liver_9.nii.gz", b"not-training"),
                            ("../escape.nii.gz", b"invalid")]:
            info = tarfile.TarInfo(name)
            info.size = len(value)
            archive.addfile(info, io.BytesIO(value))
    blob = buffer.getvalue()
    requests = []
    def urlopen(request, timeout):
        start, end = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        requests.append((start, end))
        response = Response(blob[start:end + 1])
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(blob)}", "ETag": "same"}
        return response
    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    indexed = download.index_archive("https://example.test/archive.tar")
    assert len(indexed["members"]) == 2
    assert blob[indexed["members"][0]["offset"]:][:5] == b"image"
    assert all(end - start + 1 <= 512 for start, end in requests)


def test_server_ignoring_ranges_is_rejected(monkeypatch):
    response = Response(b"no")
    response.status = 200
    response.headers = {}
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **kw: response)
    with pytest.raises(RuntimeError, match="did not honor"):
        download.request_range("https://example.test/archive.tar", 0, 511)
