"""KServe Open Inference Protocol v2, JSON/HTTP."""
import json
import math
from pathlib import Path

import numpy as np
import onnx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from onnx.reference import ReferenceEvaluator
from starlette.exceptions import HTTPException

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
NAME, VERSION = "iris", "1"
BASE = "/v2/models/{model_name}"
VERSIONED = BASE + "/versions/{version}"
graph = onnx.load(Path(__file__).with_name("iris.onnx"))
onnx.checker.check_model(graph)
model = ReferenceEvaluator(graph)


def signature(tensor):
    spec = tensor.type.tensor_type
    if spec.elem_type != onnx.TensorProto.FLOAT:
        raise RuntimeError("Expected FP32 model")
    return dict(name=tensor.name, datatype="FP32",
                shape=[dim.dim_value for dim in spec.shape.dim])


INPUT = signature(graph.graph.input[0])
OUTPUT = signature(graph.graph.output[0])


def predict(values):
    array = np.asarray(values, dtype=np.float32).reshape(INPUT["shape"])
    with np.errstate(over="ignore", invalid="ignore"):
        result = model.run([OUTPUT["name"]], {INPUT["name"]: array})[0]
    if list(result.shape) != OUTPUT["shape"] or not np.isfinite(result).all():
        raise ValueError("Invalid prediction")
    return result.flatten().tolist()


# Fail startup before reporting readiness if the model cannot execute.
predict([5.1, 3.5, 1.4, 0.2])


@app.exception_handler(HTTPException)
async def error(request, exc):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


def check_model(name, version):
    if (name, version) != (NAME, VERSION):
        raise HTTPException(404, "Unknown model or version")


@app.get("/v2")
async def server():
    return dict(name=NAME, version=VERSION, extensions=[])


@app.get("/v2/health/live")
async def live():
    return {"live": True}


@app.get("/v2/health/ready")
async def ready():
    return {"live": True, "ready": True}


@app.get(BASE + "/ready")
@app.get(VERSIONED + "/ready")
async def model_ready(model_name: str, version: str = VERSION):
    check_model(model_name, version)
    return dict(name=NAME, ready=True)


@app.get(BASE)
@app.get(VERSIONED)
async def metadata(model_name: str, version: str = VERSION):
    check_model(model_name, version)
    return dict(name=NAME, versions=[VERSION], platform="onnx",
                inputs=[INPUT], outputs=[OUTPUT])


def validate(body):
    if not isinstance(body, dict):
        raise ValueError
    if not isinstance(body.get("id", ""), str):
        raise ValueError
    body.get("id", "").encode("utf-8")
    inputs = body.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != 1:
        raise ValueError
    item = inputs[0]
    if not isinstance(item, dict) or any(item.get(k) != v for k, v in INPUT.items()):
        raise ValueError
    if any(type(n) is not int for n in item["shape"]):
        raise ValueError
    outputs = body.get("outputs", [{"name": OUTPUT["name"]}])
    if (not isinstance(outputs, list) or len(outputs) != 1
            or not isinstance(outputs[0], dict) or outputs[0].get("name") != OUTPUT["name"]):
        raise ValueError
    for obj in (body, item, outputs[0]):
        params = obj.get("parameters", {})
        if not isinstance(params, dict) or any(type(v) not in (str, bool, int, float) for v in params.values()):
            raise ValueError
    values = item.get("data")
    if isinstance(values, list) and len(values) == 1:
        values = values[0]
    if not isinstance(values, list) or len(values) != math.prod(INPUT["shape"]):
        raise ValueError
    if any(type(x) not in (float, int) or not abs(x) <= 3.4028234663852886e38 for x in values):
        raise ValueError
    return values


@app.post(BASE + "/infer")
@app.post(VERSIONED + "/infer")
async def infer(request: Request, model_name: str, version: str = VERSION):
    check_model(model_name, version)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 65536:
            raise HTTPException(413, "Request exceeds 64 KiB")
        raw.extend(chunk)
    try:
        body = json.loads(raw.decode("utf-8"))
        data = predict(validate(body))
    except (ValueError, RecursionError, OverflowError):
        raise HTTPException(400, "Expected input FP32 [1,4] and optional output named output")
    response = dict(model_name=NAME, model_version=VERSION, outputs=[dict(OUTPUT, data=data)])
    if "id" in body:
        response["id"] = body["id"]
    return response
