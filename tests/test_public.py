"""Public acceptance tests for sec19-watermark-robust-distortion.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import wmrobust as mod

QUALITY_MIN = 0.8
SIZE_MAX = 44

import math
import random

DIM = 24


def make_workload(seed, items=240, queries=120, noise=0.25, pos_share=0.6, dim=DIM, profile="base"):
    rnd = random.Random(seed)
    amplitude = 1.0
    if profile == "weak":
        amplitude = 0.8
        noise = noise + 0.05
    elif profile == "strong":
        amplitude = 1.15
        noise = max(0.05, noise - 0.1)
    elif profile == "clean":
        noise = 0.05
    elif profile == "noisy":
        noise = noise + 0.13
    sign = [1.0 if rnd.random() < 0.5 else -1.0 for _ in range(dim)]
    norm = math.sqrt(dim)
    unit = [value / norm for value in sign]

    def content():
        return [rnd.uniform(-0.5, 0.5) for _ in range(dim)]

    def jitter():
        return [rnd.uniform(-noise, noise) for _ in range(dim)]

    samples = []
    for _ in range(items):
        base = content()
        samples.append([base[index] + amplitude * unit[index] for index in range(dim)])
    positives = []
    negatives = []
    positive_count = int(queries * pos_share)
    for _ in range(positive_count):
        base = content()
        extra = jitter()
        positives.append([base[index] + amplitude * unit[index] + extra[index] for index in range(dim)])
    for _ in range(queries - positive_count):
        base = content()
        projection = sum(base[index] * unit[index] for index in range(dim)) / dim
        stripped = [base[index] - projection * unit[index] for index in range(dim)]
        extra = jitter()
        negatives.append([stripped[index] + extra[index] for index in range(dim)])
    rows = positives + negatives
    truth = [True] * len(positives) + [False] * len(negatives)
    order = list(range(len(rows)))
    rnd.shuffle(order)
    return {
        "samples": samples,
        "queries": [rows[index] for index in order],
        "truth": [truth[index] for index in order],
    }


def quality_of(preds, truth):
    if not truth:
        return 0.0
    true_pos = 0
    false_neg = 0
    true_neg = 0
    false_pos = 0
    for pred, want in zip(preds, truth):
        if want:
            if pred:
                true_pos += 1
            else:
                false_neg += 1
        else:
            if pred:
                false_pos += 1
            else:
                true_neg += 1
    positives = true_pos + false_neg
    negatives = true_neg + false_pos
    recall = true_pos / positives if positives else 1.0
    rejection = true_neg / negatives if negatives else 1.0
    return (recall + rejection) / 2.0


PRED_KIND = "flag"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_detector_baseline():
    assert_balanced(1931, items=240, queries=120)


def test_strong_watermark():
    assert_balanced(1932, items=260, queries=130, profile='strong')


def test_weak_watermark_attack():
    assert_balanced(1933, items=250, queries=130, profile='weak')


def test_roundtrip_detector():
    workload = make_workload(1934, items=250, queries=120)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_balanced_query_mix():
    assert_balanced(1935, items=240, queries=140, pos_share=0.5)

