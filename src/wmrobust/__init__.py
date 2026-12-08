"""Watermark detector (initial implementation).

The detector keeps the watermark direction on a coarse two bit grid, the smallest
profile the edge build supports, together with the decision threshold.
"""

import math
import struct

_MAGIC = b"WM0"
_CAPACITY = 24
_LEVELS = (-0.5, 0.0, 0.5)


def _encode(value):
    if value < -0.25:
        return 0
    if value < 0.25:
        return 1
    return 2


def _pack(codes):
    payload = bytearray()
    for index in range(0, len(codes), 4):
        byte = 0
        for offset, code in enumerate(codes[index:index + 4]):
            byte |= (code & 0x03) << (2 * offset)
        payload.append(byte)
    return bytes(payload)


def _direction(codes):
    values = [_LEVELS[code] for code in codes]
    length = math.sqrt(sum(value * value for value in values))
    if length == 0.0:
        return None
    return [value / length for value in values]


def _clamp(value):
    if value > 127:
        return 127
    if value < -127:
        return -127
    return value


def fit(samples):
    rows = []
    for row in samples:
        values = [float(value) for value in row]
        if not values:
            continue
        if len(values) > _CAPACITY:
            values = values[:_CAPACITY]
        rows.append(values)
    if not rows:
        return {"dim": 0, "codes": bytes(0), "threshold": 0}
    dim = len(rows[0])
    total = [0.0] * dim
    for values in rows:
        for index in range(min(dim, len(values))):
            total[index] += values[index]
    norm = math.sqrt(sum(value * value for value in total))
    if norm == 0.0:
        return {"dim": dim, "codes": bytes((dim + 3) // 4), "threshold": 0}
    codes = [_encode(value / norm) for value in total]
    direction = _direction(codes)
    probes = []
    for values in rows:
        span = math.sqrt(sum(value * value for value in values)) or 1.0
        if direction is None:
            probes.append(0.0)
        else:
            probes.append(sum(a * b for a, b in zip(values, direction)) / span)
    probes.sort()
    threshold = probes[len(probes) // 2] * 0.5
    return {"dim": dim, "codes": _pack(codes), "threshold": _clamp(int(round(threshold * 127.0)))}


def score(model, queries):
    codes = []
    for byte in model["codes"]:
        for offset in range(4):
            codes.append((byte >> (2 * offset)) & 0x03)
    dim = model["dim"]
    direction = _direction(codes[:dim]) if dim else None
    threshold = model["threshold"] / 127.0
    out = []
    for query in queries:
        values = [float(value) for value in list(query)[:dim]]
        if direction is None or len(values) != dim:
            out.append(False)
            continue
        span = math.sqrt(sum(value * value for value in values)) or 1.0
        projection = sum(a * b for a, b in zip(values, direction)) / span
        out.append(projection >= threshold)
    return out


def serialize(model):
    return _MAGIC + bytes([model["dim"]]) + model["codes"] + struct.pack(">b", model["threshold"])


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported detector format")
    dim = data[3]
    width = (dim + 3) // 4
    return {
        "dim": dim,
        "codes": data[4:4 + width],
        "threshold": struct.unpack(">b", data[4 + width:5 + width])[0],
    }