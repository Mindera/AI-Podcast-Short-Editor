"""Project-local assets: caption font and the YuNet face model, downloaded on first use."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

from .util import log, tool_home

# Each asset has a mirror: some networks block one host (e.g. GitHub raw content behind a proxy).
# URLs are pinned to a commit and every download is checked against a SHA-256, so a changed upstream branch or a
# tampered mirror can't swap in a different font or model (the ONNX file is parsed by OpenCV's native code).
_MONTSERRAT_REV = "555facfb2a18c72c3c0380f0d9c0f060453a9058"
MONTSERRAT_URLS = (
    f"https://github.com/JulietaUla/Montserrat/raw/{_MONTSERRAT_REV}/fonts/ttf/Montserrat-ExtraBold.ttf",
    f"https://cdn.jsdelivr.net/gh/JulietaUla/Montserrat@{_MONTSERRAT_REV}/fonts/ttf/Montserrat-ExtraBold.ttf",
)
MONTSERRAT_SHA256 = "d3ac6a843d3ba6d5cafd44cf39e437055c8aed7e261010f595f57d3c7b3e2c1b"
YUNET_URLS = (
    "https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/"
    "face_detection_yunet_2023mar.onnx",
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
# Preference order among PP Neue Machina weights, heaviest first.
MACHINA_WEIGHTS = ("Ultrabold", "UltraBold", "Extrabold", "ExtraBold", "Bold", "Black", "Medium", "Regular")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _verified(dest: Path, sha256: str) -> bool:
    """True if `dest` exists with the expected content; a mismatching file is moved aside (never trusted)."""
    if not dest.exists():
        return False
    if _sha256(dest) == sha256:
        return True
    os.replace(dest, dest.with_name(dest.name + ".bad"))
    return False


def _download(urls: tuple[str, ...], dest: Path, sha256: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    errors = []
    for url in urls:
        log(f"downloading {dest.name} ← {url.split('/')[2]}")
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            if (got := _sha256(tmp)) != sha256:  # an error page, a git-lfs pointer, or a tampered file
                raise OSError(f"checksum mismatch: got sha256 {got}, expected {sha256}")
            os.replace(tmp, dest)
            return dest
        except Exception as e:
            errors.append(f"{url}: {e}")
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {dest.name}:\n  " + "\n  ".join(errors))


def font_path(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise SystemExit(f"font not found: {p}")
        return p
    for fonts in (Path.cwd() / "fonts", tool_home() / "fonts"):
        machina = sorted(fonts.glob("PPNeueMachina-*.otf"))
        for weight in MACHINA_WEIGHTS:
            for f in machina:
                if weight in f.stem:
                    return f
        if machina:
            return machina[0]
    dest = tool_home() / "fonts" / "Montserrat-ExtraBold.ttf"
    return dest if _verified(dest, MONTSERRAT_SHA256) else _download(MONTSERRAT_URLS, dest, MONTSERRAT_SHA256)


def yunet_path() -> Path:
    dest = tool_home() / "models" / "face_detection_yunet_2023mar.onnx"
    return dest if _verified(dest, YUNET_SHA256) else _download(YUNET_URLS, dest, YUNET_SHA256)


def ensure_assets(explicit_font: str | None = None) -> None:
    font_path(explicit_font)
    yunet_path()
