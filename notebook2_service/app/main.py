import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from .model import FundMLP, audit_state_dict, ARCHITECTURE_ID
from .preprocessing import FundPreprocessor
from .schemas import Fund, Prediction, BatchRequest, BatchPrediction

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "model_bundle"))
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fund-api")
STATE = {}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(model_dir):
    metadata = json.loads((model_dir / "metadata.json").read_text())
    if metadata["model"]["architecture"] != ARCHITECTURE_ID or metadata["model"]["input_size"] != 3:
        raise RuntimeError("Unsupported model architecture")
    if sha256(model_dir / "model.pt") != metadata["artifact"]["model_sha256"]:
        raise RuntimeError("Model checksum mismatch")
    if sha256(model_dir / "preprocessing.json") != metadata["artifact"]["preprocessing_sha256"]:
        raise RuntimeError("Preprocessing checksum mismatch")
    state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    hidden_size = metadata["model"]["hidden_size"]
    if not audit_state_dict(state, hidden_size)["ok"]:
        raise RuntimeError("Model failed the artifact audit")
    model = FundMLP(hidden_size)
    model.load_state_dict(state, strict=True)
    model.eval()
    pre = FundPreprocessor.load(model_dir / "preprocessing.json")
    if pre.feature_order != metadata["model"]["feature_order"]:
        raise RuntimeError("Feature order mismatch")
    return model, pre, metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "1")))
    model, pre, metadata = load_bundle(MODEL_DIR)
    STATE.update(model=model, pre=pre, metadata=metadata)
    log.info("Loaded model version %s", metadata["model_version"])
    yield
    STATE.clear()


app = FastAPI(title="Mutual Fund Return Inference API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def add_timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    if "metadata" in STATE:
        response.headers["X-Model-Version"] = STATE["metadata"]["model_version"]
    log.info("%s %s -> %s in %.2f ms", request.method, request.url.path, response.status_code, ms)
    return response


def _predict(records):
    try:
        x = torch.from_numpy(STATE["pre"].transform(records))
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    with torch.inference_mode():
        predictions = STATE["model"](x).squeeze(1)
    if not torch.isfinite(predictions).all():
        raise HTTPException(status_code=422, detail="Input produced a non-finite prediction")
    return [Prediction(predicted_return=p, model_version=STATE["metadata"]["model_version"])
            for p in predictions.tolist()]


@app.get("/health")
def health():
    return {"status": "ok" if "model" in STATE else "loading", "model_loaded": "model" in STATE}


@app.get("/model")
def model_info():
    return STATE["metadata"]


@app.post("/predict", response_model=Prediction)
def predict(fund: Fund):
    return _predict([fund.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(batch: BatchRequest):
    preds = _predict([fund.model_dump() for fund in batch.funds])
    return BatchPrediction(model_version=STATE["metadata"]["model_version"], count=len(preds), predictions=preds)
