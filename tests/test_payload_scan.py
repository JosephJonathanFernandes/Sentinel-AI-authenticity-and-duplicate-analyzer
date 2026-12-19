"""Tests for the read-only hidden-payload / container anomaly scanner."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from sentinel.app.forensics.payload_scan import (
    find_signatures,
    scan_payload,
)


def _png(path, size=(64, 64)):
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[::2, ::2] = 200
    arr[1::2, 1::2] = 35
    Image.fromarray(arr, mode="RGB").save(path, "PNG")
    return path


def _jpeg(path, size=(64, 64)):
    Image.new("RGB", size, (120, 60, 30)).save(path, "JPEG", quality=90)
    return path


def test_clean_png_has_no_payload_anomaly(tmp_path):
    path = _png(tmp_path / "clean.png")
    result = scan_payload(path)

    assert result.error is None
    assert result.detected_format == "png"
    assert result.trailing_bytes == 0
    assert result.has_appended_data is False
    assert result.risk_level == "none"
    assert result.signatures == []
    assert result.anomalies == []
    assert 0.0 <= result.lsb_ones_ratio <= 1.0
    assert result.lsb_entropy_bits is not None
    assert 0.0 <= result.lsb_entropy_bits <= 8.0
    assert set(result.lsb_channel_ones) == {"R", "G", "B"}
    assert result.scan_truncated is False


def test_appended_zip_signature_is_detected_without_leaking_bytes(tmp_path):
    path = _png(tmp_path / "stego.png")
    original_size = path.stat().st_size
    secret = b"TOP-SECRET-PAYLOAD-DATA"
    with path.open("ab") as handle:
        handle.write(b"PK\x03\x04")
        handle.write(secret)

    result = scan_payload(path)

    assert result.detected_format == "png"
    assert result.trailer_offset == original_size
    assert result.trailing_bytes == len(b"PK\x03\x04") + len(secret)
    assert result.has_appended_data is True
    assert result.risk_level == "medium"
    assert len(result.signatures) == 1
    signature = result.signatures[0]
    assert signature.kind == "zip_archive"
    assert signature.offset == original_size
    assert signature.severity == "suspicious"
    assert any("ZIP archive" in anomaly for anomaly in result.anomalies)
    assert any("byte(s) of appended data" in anomaly for anomaly in result.anomalies)

    # Results must expose metadata only, never raw appended bytes.
    serialised = json.dumps(result.as_dict())
    assert "TOP-SECRET" not in serialised
    assert b"TOP-SECRET" not in serialised.encode()


def test_jpeg_appended_pdf_and_zero_padding(tmp_path):
    pdf_path = _jpeg(tmp_path / "with_pdf.jpg")
    original = pdf_path.read_bytes()
    with pdf_path.open("ab") as handle:
        handle.write(b"%PDF-1.7\nfake")

    result = scan_payload(pdf_path)
    assert result.detected_format == "jpeg"
    assert result.trailing_bytes == len(b"%PDF-1.7\nfake")
    assert result.risk_level == "medium"
    assert [sig.kind for sig in result.signatures] == ["pdf_document"]
    assert result.signatures[0].offset == len(original)

    padded_path = _jpeg(tmp_path / "padded.jpg")
    with padded_path.open("ab") as handle:
        handle.write(b"\x00" * 128)
    padded = scan_payload(padded_path)
    assert padded.trailing_bytes == 128
    assert padded.trailing_zero_padding is True
    assert padded.risk_level == "low"
    assert padded.signatures == []
    assert any("zero padding" in note for note in padded.notes)


def test_dangerous_signature_raises_risk_to_high(tmp_path):
    path = _png(tmp_path / "payload.png")
    with path.open("ab") as handle:
        handle.write(b"\x7fELF" + b"\x00" * 32)

    result = scan_payload(path)

    assert result.risk_level == "high"
    assert result.has_dangerous_signature is True
    assert any(sig.kind == "elf_executable" for sig in result.signatures)


def test_find_signatures_validates_pe_header():
    # Minimal fake PE: MZ at 0, e_lfanew at 0x3C points to 0x40, PE\0\0 there.
    fake_pe = bytearray(0x44)
    fake_pe[0:2] = b"MZ"
    fake_pe[0x3C:0x40] = (0x40).to_bytes(4, "little")
    fake_pe[0x40:0x44] = b"PE\x00\x00"

    hits = find_signatures(bytes(fake_pe))
    assert [hit.kind for hit in hits] == ["pe_executable"]
    assert hits[0].severity == "dangerous"

    # "MZ" without a valid PE header must not be reported.
    assert find_signatures(b"xxMZ" + b"\x00" * 64) == []


def test_signatures_inside_data_and_png_signature(tmp_path):
    path = _png(tmp_path / "polyglot.png")
    with path.open("ab") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)
        handle.write(b"-----BEGIN PRIVATE KEY-----")

    result = scan_payload(path)
    kinds = {sig.kind for sig in result.signatures}
    assert "png_image" in kinds
    assert "private_key" in kinds
    assert result.risk_level == "high"
    # Every reported offset is inside the trailing region.
    assert all(sig.offset >= result.trailer_offset for sig in result.signatures)


def test_missing_file_returns_error_result(tmp_path):
    result = scan_payload(tmp_path / "does_not_exist.png")

    assert result.risk_level == "error"
    assert result.error is not None
    assert "not found" in result.error.lower()
    payload = result.as_dict()
    assert payload["error"] == result.error
    assert payload["risk_level"] == "error"


def test_lsb_stats_are_bounded(tmp_path):
    path = _png(tmp_path / "lsb.png", (40, 40))
    result = scan_payload(path)

    assert result.lsb_ones_ratio is not None
    assert 0.0 <= result.lsb_ones_ratio <= 1.0
    for value in result.lsb_channel_ones.values():
        assert 0.0 <= value <= 1.0
    assert result.lsb_entropy_bits is not None
    assert result.lsb_entropy_bits <= 8.0
    assert any("informational only" in note for note in result.notes)
