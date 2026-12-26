"""Dense layers of the pinned Iris graph. Weights are exported at build time."""
import json
import math
from pathlib import Path
from struct import Struct

fp32 = Struct("<f")


def predict(values):
    x = [fp32.unpack(fp32.pack(v))[0] for v in values]
    for i, (weights, bias) in enumerate(LAYERS):
        x = [b + math.fsum(w * v for w, v in zip(row, x)) for row, b in zip(weights, bias)]
        if i < 2:
            x = [max(0.0, v) for v in x]
    peak = max(x)
    exps = [math.exp(v - peak) for v in x]
    total = sum(exps)
    return [fp32.unpack(fp32.pack(v / total))[0] for v in exps]


INPUT, OUTPUT, LAYERS = json.loads(Path(__file__).with_name("iris.json").read_text())
