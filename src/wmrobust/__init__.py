"""Watermark detector: a matched filter over the embedded direction.

The edge build has to answer "does this vector carry the mark?" from a
detector that itself must fit in 44 serialized bytes.  The watermark lives in
a fixed direction spread across the coordinates, so the detector only needs
that direction plus one decision threshold.

Recovery: every enrolment sample is watermarked, so averaging them cancels
the unstructured content and leaves the watermark direction scaled by the
common amplitude.  The unit direction is quantized to a signed uniform grid,
packed to the bit budget, and the threshold is set midway between the marked
and (expected-empty) unmarked class means, measured through the *restored*
direction so quantization cannot shift the operating point.

Serialized layout (big endian)::

    3 bytes magic "WM1" | 2 bytes dim | 1 byte bits | 2 bytes threshold
    | ceil(count * bits / 8) bytes of quantized direction

``bits`` follows from ``dim`` so the payload never exceeds the budget:
8 bits for dim <= 36, 4 bits for dim <= 72, 2 bits for dim <= 144, 1 bit
for dim <= 288.  Vectors beyond 288 coordinates are truncated to their first
288 entries, the most the budget can carry.  The threshold is a signed 16-bit
fixed point value in units of 1/1024, which round-trips exactly, so
serialization is deterministic.
"""

import bisect
import math
import struct

_MAGIC = b"WM1"
_MAX_BYTES = 44
_THRESHOLD_SCALE = 1024.0
_HEADER_BYTES = 8              # magic 3, dim 2, bits 1, threshold 2

_LEVELS = {
    1: (-1.0, 1.0),
    2: (-3.0, -1.0, 1.0, 3.0),
    4: tuple(float(level) for level in range(-7, 8)),
    8: tuple(float(level) for level in range(-127, 128)),
}


def _bits_for(dim):
    room = _MAX_BYTES - _HEADER_BYTES
    for bits in (8, 4, 2, 1):
        if (dim * bits + 7) // 8 <= room:
            return bits
    return 1


def _guard(dim, bits):
    """Coordinates of the direction that fit in the serialized payload."""
    room = _MAX_BYTES - _HEADER_BYTES
    return min(dim, room * (8 // bits))


def _width(count, bits):
    return (count * bits + 7) // 8


# -- quantization ------------------------------------------------------------

def _encode(value, bits):
    """Index of the grid level closest to ``value``."""
    levels = _LEVELS[bits]
    target = value * max(abs(level) for level in levels)
    index = bisect.bisect_left(levels, target)
    if index <= 0:
        return 0
    if index >= len(levels):
        return len(levels) - 1
    return index if abs(levels[index] - target) < abs(levels[index - 1] - target) else index - 1


def _pack(codes, bits):
    if bits == 8:
        return bytes(code & 0xFF for code in codes)
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    payload = bytearray()
    for start in range(0, len(codes), per_byte):
        byte = 0
        for offset, code in enumerate(codes[start:start + per_byte]):
            byte |= (code & mask) << (bits * offset)
        payload.append(byte)
    return bytes(payload)


def _unpack(data, bits, count):
    if bits == 8:
        return list(data[:count])
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    codes = []
    for byte in data:
        for offset in range(per_byte):
            codes.append((byte >> (bits * offset)) & mask)
            if len(codes) == count:
                return codes
    return codes


def _direction(codes, bits):
    """Unit vector reconstructed from the packed codes, or ``None``."""
    levels = _LEVELS[bits]
    values = [levels[code] if 0 <= code < len(levels) else 0.0 for code in codes]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return None
    return [value / norm for value in values]


def _project(direction, values):
    return sum(a * b for a, b in zip(values, direction))


# -- threshold ---------------------------------------------------------------

def _quantize_threshold(value):
    limit = 32767 / _THRESHOLD_SCALE
    if value > limit:
        value = limit
    if value < -limit:
        value = -limit
    return int(round(value * _THRESHOLD_SCALE))


_EMPTY = {"dim": 0, "codes": b"", "bits": 1, "threshold": 0}


def fit(samples):
    rows = []
    for row in samples:
        values = [float(value) for value in row]
        if values:
            rows.append(values)
    if not rows:
        return dict(_EMPTY)

    dim = len(rows[0])
    bits = _bits_for(dim)
    count = _guard(dim, bits)

    # Mean of watermarked enrolment samples -> watermark direction.
    total = [0.0] * count
    for values in rows:
        for index in range(min(count, len(values), dim)):
            total[index] += values[index]
    norm = math.sqrt(sum(value * value for value in total))
    if norm == 0.0:
        return {"dim": dim, "codes": bytes(_width(count, bits)),
                "bits": bits, "threshold": 0}
    packed = _pack([_encode(value / norm, bits) for value in total], bits)

    # Calibrate on the restored direction: enrolment projections estimate the
    # marked-class mean; unmarked content has mean zero, so the balanced
    # decision boundary sits halfway.  The median shrugs off content outliers.
    direction = _direction(_unpack(packed, bits, count), bits)
    probe = [_project(direction, values) for values in rows]
    amplitude = sorted(probe)[len(probe) // 2] if probe else 0.0
    return {"dim": dim, "codes": packed, "bits": bits,
            "threshold": _quantize_threshold(amplitude * 0.5)}


def score(model, queries):
    dim = model["dim"]
    bits = model["bits"]
    count = _guard(dim, bits)
    direction = _direction(_unpack(model["codes"], bits, count), bits)
    threshold = model["threshold"] / _THRESHOLD_SCALE

    result = []
    for query in queries:
        values = [float(value) for value in list(query)[:count]]
        if direction is None or len(values) != count:
            result.append(False)
        else:
            result.append(_project(direction, values) >= threshold)
    return result


def serialize(model):
    dim = min(int(model["dim"]), 0xFFFF)
    bits = model["bits"]
    width = _width(_guard(dim, bits), bits)
    return (b"WM1"
            + struct.pack(">H", dim)
            + bytes([bits])
            + struct.pack(">h", _quantize_threshold(model["threshold"] / _THRESHOLD_SCALE))
            + bytes(model["codes"])[:width])


def deserialize(data):
    if len(data) < _HEADER_BYTES or data[:3] != _MAGIC:
        raise ValueError("unsupported detector format")
    dim = struct.unpack(">H", data[3:5])[0]
    bits = data[5]
    if bits not in _LEVELS:
        raise ValueError("unsupported quantization width")
    threshold = struct.unpack(">h", data[6:8])[0]
    count = _guard(dim, bits)
    width = _width(count, bits)
    return {"dim": dim, "codes": data[8:8 + width], "bits": bits,
            "threshold": threshold}
