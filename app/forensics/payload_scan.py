"""Read-only container and hidden-payload scanner.

Inspects the *structure* of an image file for signs that data was appended
after the image ends, that another file format is embedded in trailing data,
or that the least-significant bits look unusually random (an informational
steganography hint only).

Safety & honesty rules
----------------------

* **Read-only.** Files are never modified or rewritten.
* **No raw payload exposure.** Results contain offsets, lengths, signature
  names, and statistics only — never the embedded bytes themselves.
* **Findings are structural observations, not verdicts.** Appended data can
  be benign vendor metadata or padding; near-random LSBs are normal in many
  natural and compressed images. Neither is proof of malicious intent,
  steganography, or AI generation.
* **Bounded memory.** Only a limited head/tail window of large files is read.
* **Structural parsing first.** For files within the scan window, JPEG, PNG,
  GIF, and classic TIFF containers are parsed structurally so that marker-like
  bytes inside appended data cannot masquerade as the real container trailer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

DEFAULT_MAX_BYTES = 64 * 1024 * 1024  # whole-file window for normal images
LARGE_FILE_TAIL_BYTES = 32 * 1024 * 1024
HEAD_BYTES = 1024 * 1024
MAX_LSB_PIXELS = 1_000_000


# ---------------------------------------------------------------------------
# Signatures (prefix -> kind, label, severity)
# ---------------------------------------------------------------------------
SIGNATURES: tuple[tuple[bytes, str, str, str], ...] = (
    (b"PK\x03\x04", "zip_archive", "ZIP archive", "suspicious"),
    (b"PK\x05\x06", "zip_archive_empty", "ZIP end-of-central-directory", "suspicious"),
    (b"%PDF-", "pdf_document", "PDF document", "suspicious"),
    (b"\x89PNG\r\n\x1a\n", "png_image", "PNG image", "suspicious"),
    (b"\xff\xd8\xff", "jpeg_image", "JPEG image", "suspicious"),
    (b"GIF87a", "gif_image", "GIF image", "suspicious"),
    (b"GIF89a", "gif_image", "GIF image", "suspicious"),
    (b"Rar!\x1a\x07", "rar_archive", "RAR archive", "suspicious"),
    (b"7z\xbc\xaf\x27\x1c", "7z_archive", "7-Zip archive", "suspicious"),
    (b"\x1f\x8b\x08", "gzip_stream", "gzip stream", "suspicious"),
    (b"SQLite format 3\x00", "sqlite_database", "SQLite database", "suspicious"),
    (b"<?php", "php_script", "PHP code", "dangerous"),
    (b"<script", "script_tag", "HTML script tag", "dangerous"),
    (b"-----BEGIN PRIVATE KEY-----", "private_key", "PEM private key", "dangerous"),
    (b"-----BEGIN OPENSSH PRIVATE KEY-----", "private_key", "OpenSSH private key", "dangerous"),
    (b"\x7fELF", "elf_executable", "ELF executable", "dangerous"),
)

_RISK_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------
@dataclass
class EmbeddedSignature:
    """One format signature found in the scanned region."""

    offset: int
    kind: str
    label: str
    severity: str  # "suspicious" | "dangerous"

    def as_dict(self) -> dict:
        return {
            "offset": self.offset,
            "kind": self.kind,
            "label": self.label,
            "severity": self.severity,
        }


@dataclass
class PayloadScanResult:
    """Outcome of scanning one image file for container anomalies."""

    path: str
    file_name: str
    size_bytes: int = 0
    detected_format: Optional[str] = None
    trailer_offset: Optional[int] = None
    trailing_bytes: int = 0
    trailing_zero_padding: bool = False
    signatures: list[EmbeddedSignature] = field(default_factory=list)
    lsb_ones_ratio: Optional[float] = None
    lsb_channel_ones: dict[str, float] = field(default_factory=dict)
    lsb_entropy_bits: Optional[float] = None
    risk_level: str = "none"  # none | low | medium | high | error
    anomalies: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: Optional[str] = None
    scan_truncated: bool = False
    scanned_bytes: int = 0

    @property
    def has_appended_data(self) -> bool:
        return self.trailing_bytes > 0

    @property
    def has_dangerous_signature(self) -> bool:
        return any(sig.severity == "dangerous" for sig in self.signatures)

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "file_name": self.file_name,
            "size_bytes": self.size_bytes,
            "detected_format": self.detected_format,
            "trailer_offset": self.trailer_offset,
            "trailing_bytes": self.trailing_bytes,
            "trailing_zero_padding": self.trailing_zero_padding,
            "has_appended_data": self.has_appended_data,
            "signatures": [sig.as_dict() for sig in self.signatures],
            "lsb_ones_ratio": self.lsb_ones_ratio,
            "lsb_channel_ones": dict(self.lsb_channel_ones),
            "lsb_entropy_bits": self.lsb_entropy_bits,
            "risk_level": self.risk_level,
            "anomalies": list(self.anomalies),
            "notes": list(self.notes),
            "error": self.error,
            "scan_truncated": self.scan_truncated,
            "scanned_bytes": self.scanned_bytes,
        }


# ---------------------------------------------------------------------------
# Format / trailer helpers
# ---------------------------------------------------------------------------
def _detect_format(head: bytes, suffix: str = "") -> Optional[str]:
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head.startswith(b"BM"):
        return "bmp"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return "tiff"
    suffix = suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "jpeg"
    if suffix == ".png":
        return "png"
    if suffix == ".gif":
        return "gif"
    if suffix == ".bmp":
        return "bmp"
    if suffix == ".webp":
        return "webp"
    if suffix in (".tif", ".tiff"):
        return "tiff"
    return None


def _png_structural_end(data: bytes) -> Optional[int]:
    """Walk PNG chunks from the signature and return the offset past IEND."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    total = len(data)
    pos = 8
    while pos + 12 <= total:
        length = int.from_bytes(data[pos : pos + 4], "big")
        chunk_type = data[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if chunk_end > total:
            return None
        if chunk_type == b"IEND":
            return chunk_end if length == 0 else None
        pos = chunk_end
    return None


def _jpeg_structural_end(data: bytes) -> Optional[int]:
    """Walk JPEG markers and entropy-coded scans to the real EOI marker."""
    total = len(data)
    if total < 4 or data[:2] != b"\xff\xd8":
        return None
    pos = 2
    while pos < total:
        if data[pos] != 0xFF:
            return None
        # Skip fill bytes before the marker code.
        while pos < total and data[pos] == 0xFF:
            pos += 1
        if pos >= total:
            return None
        marker = data[pos]
        pos += 1
        if marker == 0xD9:  # EOI
            return pos
        # Standalone markers without a length field.
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            continue
        if pos + 2 > total:
            return None
        segment_length = int.from_bytes(data[pos : pos + 2], "big")
        if segment_length < 2 or pos + segment_length > total:
            return None
        pos += segment_length
        if marker != 0xDA:  # not SOS
            continue
        # Entropy-coded scan data: skip stuffed 0xFF 0x00 and RST markers
        # until the next real marker segment begins.
        while pos < total:
            marker_pos = data.find(b"\xff", pos)
            if marker_pos < 0:
                return None
            scan = marker_pos + 1
            while scan < total and data[scan] == 0xFF:
                scan += 1
            if scan >= total:
                return None
            code = data[scan]
            if code == 0x00 or 0xD0 <= code <= 0xD7:
                pos = scan + 1
                continue
            pos = scan - 1
            break
    return None


def _gif_structural_end(data: bytes) -> Optional[int]:
    """Walk GIF blocks and return the offset just past the 0x3B trailer."""
    total = len(data)
    if total < 13 or not data.startswith((b"GIF87a", b"GIF89a")):
        return None

    def skip_subblocks(pos: int) -> Optional[int]:
        while True:
            if pos >= total:
                return None
            size = data[pos]
            pos += 1
            if size == 0:
                return pos
            pos += size
            if pos > total:
                return None

    packed = data[10]
    pos = 13
    if packed & 0x80:
        pos += 3 * (1 << ((packed & 0x07) + 1))
    if pos > total:
        return None
    while pos < total:
        block = data[pos]
        if block == 0x3B:  # trailer
            return pos + 1
        if block == 0x21:  # extension: introducer + label + sub-blocks
            if pos + 2 > total:
                return None
            pos = skip_subblocks(pos + 2)
            if pos is None:
                return None
        elif block == 0x2C:  # image descriptor
            if pos + 10 > total:
                return None
            packed_image = data[pos + 9]
            pos += 10
            if packed_image & 0x80:
                pos += 3 * (1 << ((packed_image & 0x07) + 1))
            if pos >= total:
                return None
            pos += 1  # LZW minimum code size
            pos = skip_subblocks(pos)
            if pos is None:
                return None
        else:
            return None
    return None


_TIFF_TYPE_SIZES = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
    13: 4,
    16: 8,
    17: 8,
    18: 8,
}
_TIFF_IFD_POINTER_TAGS = {330, 34665, 34853, 40965}
_TIFF_VALUE_TAGS = {273, 279, 324, 325} | _TIFF_IFD_POINTER_TAGS


def _tiff_structural_end(data: bytes) -> Optional[int]:
    """Estimate the end of referenced TIFF data from classic IFD metadata.

    TIFF has no end-of-file marker.  The highest referenced end among IFD
    tables, out-of-line tag values, and strip/tile payloads is the best
    structural boundary available; bytes beyond it are reported as trailing
    observations.
    """
    total = len(data)
    if total < 8:
        return None
    if data[:2] == b"II":
        endian = "little"
    elif data[:2] == b"MM":
        endian = "big"
    else:
        return None
    if int.from_bytes(data[2:4], endian) != 42:  # classic TIFF only
        return None

    def u16(pos: int) -> int:
        return int.from_bytes(data[pos : pos + 2], endian)

    def u32(pos: int) -> int:
        return int.from_bytes(data[pos : pos + 4], endian)

    def read_ints(pos: int, typ: int, count: int) -> list[int]:
        if count <= 0 or count > 100_000:
            return []
        if typ == 1:
            width = 1
        elif typ == 3:
            width = 2
        elif typ in (4, 13):
            width = 4
        elif typ in (16, 18):
            width = 8
        else:
            return []
        if pos + count * width > total:
            return []
        return [
            int.from_bytes(
                data[pos + index * width : pos + (index + 1) * width], endian
            )
            for index in range(count)
        ]

    first_ifd = u32(4)
    if first_ifd < 8 or first_ifd >= total:
        return None

    max_end = 8
    pending: list[int] = [first_ifd]
    visited: set[int] = set()
    while pending and len(visited) < 128:
        offset = pending.pop(0)
        if offset == 0 or offset in visited:
            continue
        visited.add(offset)
        if offset < 8 or offset + 2 > total:
            max_end = max(max_end, offset + 2)
            continue
        entry_count = u16(offset)
        if entry_count > 10_000:
            return None
        table_end = offset + 2 + entry_count * 12 + 4
        max_end = max(max_end, table_end)
        if table_end > total:
            continue

        strip_offsets: list[int] = []
        strip_counts: list[int] = []
        tile_offsets: list[int] = []
        tile_counts: list[int] = []
        for index in range(entry_count):
            entry = offset + 2 + index * 12
            tag = u16(entry)
            typ = u16(entry + 2)
            count = u32(entry + 4)
            size = _TIFF_TYPE_SIZES.get(typ)
            if size is None or count == 0 or count > 10_000_000:
                continue
            byte_length = count * size
            if byte_length <= 4:
                value_pos = entry + 8
            else:
                value_pos = u32(entry + 8)
                max_end = max(max_end, value_pos + byte_length)
            if tag not in _TIFF_VALUE_TAGS:
                continue
            values = read_ints(value_pos, typ, count)
            if not values:
                continue
            if tag == 273:
                strip_offsets = values
            elif tag == 279:
                strip_counts = values
            elif tag == 324:
                tile_offsets = values
            elif tag == 325:
                tile_counts = values
            elif tag == 330:
                pending.extend(value for value in values if value)
            else:
                pending.append(values[0])

        for offsets, counts in (
            (strip_offsets, strip_counts),
            (tile_offsets, tile_counts),
        ):
            for index, start in enumerate(offsets):
                if index < len(counts) and counts[index] > 0:
                    max_end = max(max_end, start + counts[index])
                else:
                    max_end = max(max_end, start)

        next_ifd = u32(table_end - 4)
        if next_ifd:
            pending.append(next_ifd)
    return max_end if max_end > 0 else None


def _find_trailer_end(
    fmt: Optional[str], data: bytes, base_offset: int, head: bytes
) -> Optional[int]:
    """Return the absolute byte offset just past the container trailer.

    ``data`` may be the whole file or a tail window starting at ``base_offset``.
    When the whole file is in memory, structurally parsed containers are
    preferred so marker-like bytes in appended data do not fool detection.
    """
    if base_offset == 0:
        structural_end: Optional[int] = None
        if fmt == "png":
            structural_end = _png_structural_end(data)
        elif fmt == "jpeg":
            structural_end = _jpeg_structural_end(data)
        elif fmt == "gif":
            structural_end = _gif_structural_end(data)
        elif fmt == "tiff":
            structural_end = _tiff_structural_end(data)
        if structural_end is not None:
            return structural_end

    if fmt == "jpeg":
        idx = data.rfind(b"\xff\xd9")
        return base_offset + idx + 2 if idx >= 0 else None
    if fmt == "png":
        idx = data.rfind(b"IEND")
        end = idx + 8  # 4-byte type + 4-byte CRC after the length
        if (
            idx >= 4
            and end <= len(data)
            and data[idx - 4 : idx] == b"\x00\x00\x00\x00"
        ):
            return base_offset + end
        return None
    if fmt == "gif":
        idx = data.rfind(b"\x3b")
        return base_offset + idx + 1 if idx >= 0 else None
    if fmt == "bmp":
        if len(head) >= 6:
            declared = int.from_bytes(head[2:6], "little")
            if declared >= 26:
                return declared
        return None
    if fmt == "webp":
        if len(head) >= 8:
            declared = int.from_bytes(head[4:8], "little") + 8
            if declared >= 12:
                return declared
        return None
    return None


# ---------------------------------------------------------------------------
# Signature scanning
# ---------------------------------------------------------------------------
def find_signatures(
    data: bytes, base_offset: int = 0, *, max_hits: int = 200
) -> list[EmbeddedSignature]:
    """Find known file-format signatures inside ``data``."""
    hits: list[EmbeddedSignature] = []
    seen: set[tuple[int, str]] = set()

    def add(index: int, kind: str, label: str, severity: str) -> None:
        key = (index, kind)
        if key in seen or len(hits) >= max_hits:
            return
        seen.add(key)
        hits.append(
            EmbeddedSignature(
                offset=base_offset + index,
                kind=kind,
                label=label,
                severity=severity,
            )
        )

    for signature, kind, label, severity in SIGNATURES:
        start = 0
        while len(hits) < max_hits:
            idx = data.find(signature, start)
            if idx < 0:
                break
            add(idx, kind, label, severity)
            start = idx + 1

    # Windows PE: "MZ" alone is too weak, so validate the PE header pointer.
    start = 0
    while len(hits) < max_hits:
        idx = data.find(b"MZ", start)
        if idx < 0:
            break
        start = idx + 1
        lfanew_pos = idx + 0x3C
        if lfanew_pos + 4 > len(data):
            continue
        lfanew = int.from_bytes(data[lfanew_pos : lfanew_pos + 4], "little")
        pe_pos = idx + lfanew
        if 0 < lfanew < 4096 and data[pe_pos : pe_pos + 4] == b"PE\x00\x00":
            add(idx, "pe_executable", "Windows PE executable", "dangerous")

    hits.sort(key=lambda sig: (sig.offset, sig.kind))
    return hits


# ---------------------------------------------------------------------------
# LSB statistics
# ---------------------------------------------------------------------------
def _lsb_stats(
    path: Path, max_pixels: int = MAX_LSB_PIXELS
) -> tuple[Optional[float], dict[str, float], Optional[float], Optional[str]]:
    """Return (overall ones ratio, per-channel ones, packed entropy, error)."""
    try:
        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:  # pragma: no cover - defensive
        return None, {}, None, str(exc)

    flat = rgb.reshape(-1, 3)
    total_pixels = flat.shape[0]
    if total_pixels == 0:
        return None, {}, None, "Image has no pixels"
    if total_pixels > max_pixels:
        step = max(1, total_pixels // max_pixels)
        flat = flat[::step][:max_pixels]

    bits = flat & 1
    ones_ratio = float(bits.mean())
    channels = {
        name: float(bits[:, index].mean()) for index, name in enumerate("RGB")
    }

    flat_bits = bits.reshape(-1).astype(np.uint8)
    pad = (-len(flat_bits)) % 8
    if pad:
        flat_bits = np.concatenate([flat_bits, np.zeros(pad, dtype=np.uint8)])
    packed = np.packbits(flat_bits)
    entropy_bits: Optional[float] = None
    if packed.size:
        counts = np.bincount(packed, minlength=256).astype(np.float64)
        probs = counts[counts > 0] / counts.sum()
        entropy_bits = float(-(probs * np.log2(probs)).sum())
    return ones_ratio, channels, entropy_bits, None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def scan_payload(
    path: Path | str, *, max_bytes: int = DEFAULT_MAX_BYTES
) -> PayloadScanResult:
    """Scan one image file for appended data and embedded signatures."""
    file_path = Path(path)
    result = PayloadScanResult(path=str(file_path), file_name=file_path.name)

    if not file_path.exists() or not file_path.is_file():
        result.error = f"File not found: {file_path}"
        result.risk_level = "error"
        return result

    try:
        result.size_bytes = file_path.stat().st_size
        with file_path.open("rb") as handle:
            head = handle.read(min(HEAD_BYTES, result.size_bytes))
            if result.size_bytes <= max_bytes:
                handle.seek(0)
                data = handle.read()
                base_offset = 0
            else:
                tail_len = min(
                    LARGE_FILE_TAIL_BYTES, max(1, max_bytes), result.size_bytes
                )
                handle.seek(result.size_bytes - tail_len)
                data = handle.read(tail_len)
                base_offset = result.size_bytes - tail_len
                result.scan_truncated = True
    except OSError as exc:
        result.error = f"Could not read file: {exc}"
        result.risk_level = "error"
        return result

    result.scanned_bytes = len(data)
    result.detected_format = _detect_format(head, file_path.suffix)

    if result.scan_truncated:
        result.notes.append(
            "File is larger than the scan window; only the head and the last "
            f"{len(data)} byte(s) (tail window) were inspected."
        )

    trailer_end = _find_trailer_end(
        result.detected_format, data, base_offset, head
    )
    result.trailer_offset = trailer_end

    if trailer_end is None:
        if result.detected_format is None:
            result.notes.append(
                "Unrecognized container format; trailer boundary could not be determined."
            )
        elif result.detected_format == "tiff":
            result.notes.append(
                "TIFF has no end-of-file marker; the logical end can only be "
                "derived by parsing the full file structure."
            )
        else:
            result.notes.append(
                f"No {result.detected_format.upper()} trailer marker was found in the scanned window."
            )
    elif trailer_end < result.size_bytes:
        result.trailing_bytes = result.size_bytes - trailer_end
        trailing_start_in_data = trailer_end - base_offset
        if trailing_start_in_data < 0:
            result.notes.append(
                "Trailing data begins before the scanned tail window; only the "
                "inspected window was searched for signatures."
            )
            trailing = data
            trailing_base = base_offset
        else:
            trailing = data[trailing_start_in_data:]
            trailing_base = trailer_end
            result.trailing_zero_padding = bool(trailing) and (
                trailing.count(0) == len(trailing)
            )
        result.signatures = find_signatures(trailing, base_offset=trailing_base)
        result.anomalies.append(
            f"{result.trailing_bytes} byte(s) of appended data after the "
            f"end of the {result.detected_format.upper()} stream "
            f"(offset {trailer_end})."
        )
    elif trailer_end > result.size_bytes:
        result.notes.append(
            "Container structure extends beyond the end of the file on disk "
            "(truncated file or unusual layout)."
        )
        result.risk_level = "low"

    for signature in result.signatures:
        result.anomalies.append(
            f"{signature.label} signature at offset {signature.offset} "
            f"({signature.severity})."
        )
    if result.trailing_zero_padding:
        result.notes.append(
            "Trailing bytes are zero padding, which is usually benign "
            "(common in fixed-allocation writes)."
        )

    # Risk level combines only structural observations.
    if result.trailing_bytes == 0:
        computed_risk = "none"
    elif any(sig.severity == "dangerous" for sig in result.signatures):
        computed_risk = "high"
    elif any(sig.severity == "suspicious" for sig in result.signatures):
        computed_risk = "medium"
    else:
        computed_risk = "low"
    if _RISK_ORDER.get(computed_risk, 0) >= _RISK_ORDER.get(result.risk_level, 0):
        result.risk_level = computed_risk

    ones, channels, entropy, lsb_error = _lsb_stats(file_path)
    if lsb_error:
        result.notes.append(f"LSB statistics unavailable: {lsb_error}")
    else:
        result.lsb_ones_ratio = ones
        result.lsb_channel_ones = channels
        result.lsb_entropy_bits = entropy
        result.notes.append(
            "LSB statistics are informational only; near-random LSBs are common "
            "in natural and compressed images and are not proof of steganography."
        )

    result.notes.append(
        "Container anomalies are structural observations, not proof of "
        "malicious intent or AI generation."
    )
    return result
