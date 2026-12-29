"""Hardening: asset checksums and file names taken from the hand-editable clips.json."""

import pytest

from shorts import assets
from shorts.util import check_slug


def test_check_slug_accepts_generated_slugs():
    assert check_slug({"rank": 1, "slug": "01_why-teams-fail"}) == "01_why-teams-fail"


@pytest.mark.parametrize("slug", ["../../etc/passwd", "01/x", "..", "", ".hidden", "a b", None, "x" * 200])
def test_check_slug_rejects_paths(slug):
    with pytest.raises(ValueError):
        check_slug({"rank": 1, "slug": slug})


def test_download_rejects_checksum_mismatch(tmp_path, monkeypatch):
    src = tmp_path / "evil.bin"
    src.write_bytes(b"x" * 200_000)
    dest = tmp_path / "models" / "model.onnx"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        assets._download((src.as_uri(),), dest, "0" * 64)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


def test_download_accepts_matching_checksum(tmp_path):
    src = tmp_path / "good.bin"
    src.write_bytes(b"good")
    dest = tmp_path / "out" / "good.bin"
    assets._download((src.as_uri(),), dest, assets._sha256(src))
    assert dest.read_bytes() == b"good"


def test_tampered_cached_asset_is_not_used(tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"tampered")
    assert not assets._verified(dest, "0" * 64)
    assert not dest.exists()
    assert (tmp_path / "model.onnx.bad").exists()
