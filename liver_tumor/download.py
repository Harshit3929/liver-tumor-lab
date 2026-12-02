"""Read only labeled members from the official seekable MSD tar via HTTP ranges."""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

from .utils import json_read, json_write, sha256_file

MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar"


def request_range(url, start, end, etag=None):
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "LiverTumorLab/0.1", "Accept-Encoding": "identity"}
    if etag:
        headers["If-Match"] = etag
    response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    if response.status != 206:
        response.close()
        raise RuntimeError("Server did not honor HTTP Range; refusing to download the entire archive unexpectedly")
    expected = f"bytes {start}-{end}/"
    if not response.headers.get("Content-Range", "").startswith(expected):
        response.close()
        raise RuntimeError("Invalid Content-Range; the archive may have changed")
    return response


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url, self.position = url, 0
        with request_range(url, 0, 511) as response:
            self.size = int(response.headers["Content-Range"].split("/")[1])
            self.etag = response.headers.get("ETag")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        target = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if target < 0:
            raise ValueError("Negative archive offset")
        self.position = target
        return self.position

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Unbounded remote archive read is disabled")
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""
        with request_range(self.url, self.position, self.position + size - 1, self.etag) as response:
            data = response.read(size)
        if len(data) != size:
            raise OSError("Truncated remote tar header")
        self.position += size
        return data


def index_archive(url=MSD_URL):
    reader = RangeReader(url)
    members = []
    with tarfile.open(fileobj=reader, mode="r:") as archive:
        for member in archive:
            p = PurePosixPath(member.name)
            if (member.isfile() and len(p.parts) == 3 and p.parts[0] == "Task03_Liver"
                    and p.parts[1] in ("imagesTr", "labelsTr") and p.name.endswith(".nii.gz")
                    and not p.name.startswith("._")):
                members.append({"name": str(p), "offset": member.offset_data, "size": member.size})
    return {"url": url, "etag": reader.etag, "archive_bytes": reader.size, "members": members}


def download_msd(output, limit=None, case_ids=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    index_file = output / "msd_archive_index.json"
    if index_file.exists():
        index = json_read(index_file)
        current = RangeReader(MSD_URL)
        if index["url"] != MSD_URL or current.size != index["archive_bytes"] or current.etag != index["etag"]:
            raise ValueError("MSD archive changed since indexing. Use a new acquisition directory.")
    else:
        print("Indexing official tar headers; image payloads are skipped", flush=True)
        index = index_archive()
        json_write(index_file, index)
    names = sorted(PurePosixPath(m["name"]).name for m in index["members"] if "/imagesTr/" in m["name"])
    labels = sorted(PurePosixPath(m["name"]).name for m in index["members"] if "/labelsTr/" in m["name"])
    if len(names) != 131 or names != labels or len(set(names)) != 131:
        raise ValueError(f"Expected 131 paired labeled MSD cases, found {len(names)} images and {len(labels)} labels")
    if limit is not None and case_ids is not None:
        raise ValueError("Choose either a fixed subset size or explicit frozen-manifest case IDs")
    if case_ids is not None:
        wanted = {str(cid) + ".nii.gz" for cid in case_ids}
        if not wanted or not wanted.issubset(set(names)):
            raise ValueError("Requested case IDs must match cases in the official MSD archive")
        names = sorted(wanted)
    elif limit is not None:
        if limit < 10:
            raise ValueError("A subset must have at least ten patients; use the synthetic smoke command for code checks")
        # A fixed hash-based subset, never selected from appearance or prediction quality.
        names = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())[:limit]
    selected = [m for m in index["members"] if PurePosixPath(m["name"]).name in set(names)]
    provenance_file = output / "acquisition.json"
    provenance = json_read(provenance_file) if provenance_file.exists() else {
        "source": MSD_URL, "archive_etag": index["etag"], "license": "CC-BY-SA-4.0",
        "selection": "frozen-manifest case IDs" if case_ids is not None else "all labeled training cases" if limit is None else "fixed SHA256-ordered subset",
        "case_count": len(names), "selected_files": sorted(names), "files": {}}
    if provenance["case_count"] != len(names):
        raise ValueError("Existing acquisition used a different subset. Use a new output directory.")
    if provenance.get("selected_files", sorted(names)) != sorted(names):
        raise ValueError("Existing acquisition used different patients. Use a new output directory.")
    needed = sum(m["size"] - min(m["size"], (output / m["name"]).stat().st_size) if (output / m["name"]).exists() else m["size"] for m in selected)
    if shutil.disk_usage(output).free < needed + 1024**3:
        raise OSError(f"Need at least {(needed + 1024**3) / 1024**3:.1f} GiB for raw images; choose larger scratch storage")
    print(f"Selected {len(names)} patients, {sum(m['size'] for m in selected) / 1024**3:.2f} GiB compressed payload", flush=True)
    from tqdm import tqdm
    for member in tqdm(selected, desc="Download labeled NIfTI files"):
        path = output / member["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = provenance["files"].get(member["name"])
        if path.exists():
            if path.stat().st_size == member["size"] and previous and sha256_file(path) == previous["sha256"]:
                continue
            raise ValueError(f"Existing file is unverified or damaged: {path}. Move it aside before retrying.")
        part = path.with_name(path.name + ".part")
        for attempt in range(4):
            offset = part.stat().st_size if part.exists() else 0
            if offset > member["size"]:
                raise ValueError(f"Oversized partial file: {part}")
            if offset == member["size"]:
                break
            try:
                with request_range(MSD_URL, member["offset"] + offset,
                                   member["offset"] + member["size"] - 1, index["etag"]) as response, part.open("ab") as f:
                    for chunk in iter(lambda: response.read(1024**2), b""):
                        f.write(chunk)
                if part.stat().st_size != member["size"]:
                    raise OSError("Incomplete member download")
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(min(2**attempt, 4))
        digest = sha256_file(part)
        # Commit provenance before the rename so a crash never leaves an unexplained final file.
        provenance["files"][member["name"]] = {"bytes": member["size"], "sha256": digest}
        json_write(provenance_file, provenance)
        os.replace(part, path)
    json_write(provenance_file, provenance)
    return output / "Task03_Liver"
