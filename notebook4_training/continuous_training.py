"""Functions used for continuous training."""
import hashlib
import importlib
import json
import logging
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from app.model import FundMLP, ARCHITECTURE_ID, audit_state_dict
from app.preprocessing import FundPreprocessor, FEATURE_ORDER
from app.main import load_bundle

FEATURES = FEATURE_ORDER
TARGET = "fund_return_2021_q1"  # aligned target slot; PERIOD records the actual year
ID = "fund_symbol"
PERIOD = "target_period"
COLS = [ID, PERIOD] + FEATURES + [TARGET]
HIDDEN_SIZE, EPOCHS, BATCH_SIZE, LEARNING_RATE, SEED = 16, 20, 256, 0.003, 42
MIN_NEW_ROWS, PSI_LIMIT = 200, 0.20
GATE_TOLERANCE = 0.002  # 0.2 percentage points of return error


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(df):
    canon = df[COLS].sort_values([ID, PERIOD]).to_csv(index=False, float_format="%.12g")
    return hashlib.sha256(canon.encode()).hexdigest()


def keys(df):
    return df[ID].astype(str) + "|" + df[PERIOD].astype(str)


def to_bodies(df):
    return [{k: None if pd.isna(v) else float(v) for k, v in row.items()}
            for row in df[FEATURES].to_dict("records")]


def train_model(train_df, seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    # Fit only on the data supplied for this training run.
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
    pipe.fit(train_df[FEATURES])
    pre = FundPreprocessor({"version": FundPreprocessor.VERSION,
                            "features": FEATURES,
                            "medians": pipe.named_steps["impute"].statistics_.tolist(),
                            "means": pipe.named_steps["scale"].mean_.tolist(),
                            "scales": pipe.named_steps["scale"].scale_.tolist()})
    X = torch.from_numpy(pre.transform(to_bodies(train_df)))
    y = torch.tensor(train_df[TARGET].to_numpy(dtype=np.float32)).reshape(-1, 1)
    model = FundMLP(HIDDEN_SIZE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True)
    t0 = time.perf_counter()
    history = []
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            history.append({"epoch": epoch + 1, "train_loss": float(loss_fn(model(X), y))})
    return model, pre, time.perf_counter() - t0, history


def predict(model, pre, df):
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(pre.transform(to_bodies(df)))).flatten().numpy()


def evaluate(model, pre, df):
    p = predict(model, pre, df)
    y = df[TARGET].to_numpy(dtype=np.float32)
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p))}, p


def package(model, pre, template, data_versions, train_rows, metrics, seconds, out_dir):
    # I keep the existing metadata format for the API.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    pre.save(out_dir / "preprocessing.json")
    meta = json.loads(json.dumps(template))
    meta["model_version"] = "1.1.0"
    meta["created_at"] = now()
    meta["training"].update(data_versions=list(data_versions), train_rows=int(train_rows),
                            data="base + accepted historical periods", mlflow_run_id=None)
    meta["evaluation"] = {"split": "dev", "return_units": "decimal",
                          **{f"dev_{k}": v for k, v in metrics.items()},
                          "train_seconds": seconds}
    meta["artifact"].update(model_sha256=sha256(out_dir / "model.pt"),
                            preprocessing_sha256=sha256(out_dir / "preprocessing.json"))
    meta["environment"] = {"python": __import__("platform").python_version(),
                           "torch": str(torch.__version__), "numpy": np.__version__}
    meta["limitations"] += " Historical Q1 2020 observations are used to simulate arrivals; not evidence of live 2026 performance."
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def validate_batch(batch, train_ids, forbidden_ids, known_keys):
    b = batch.copy()
    checks = []
    if not set(COLS).issubset(b.columns) or b.empty:
        return False, b.iloc[:0], b, pd.DataFrame([("required columns and nonempty", False, "missing columns or empty")], columns=["check", "passed", "detail"])
    checks.append(("required columns and nonempty", True, "ok"))
    numeric = b[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce")
    rules = {"fund ID present and in original training funds": b[ID].notna() & b[ID].astype(str).isin(train_ids),
             "historical period is Q1 2020": b[PERIOD].eq("2020Q1"),
             "label finite and present": np.isfinite(numeric[TARGET]),
             "no duplicate fund-period inside batch": ~keys(b).duplicated(),
             "no fund-period already accepted": ~keys(b).isin(known_keys),
             "no development or test fund": ~b[ID].astype(str).isin(forbidden_ids)}
    for col in FEATURES:
        rules[f"{col}: numeric finite or missing"] = b[col].isna() | np.isfinite(numeric[col])
    ok_rows = pd.Series(True, index=b.index)
    for name, mask in rules.items():
        mask = pd.Series(mask, index=b.index).fillna(False)
        checks.append((name, bool(mask.all()), f"{int((~mask).sum())} rows fail"))
        ok_rows &= mask
    # I require at least 95% valid rows and no leakage.
    accepted = bool(ok_rows.mean() >= 0.95 and rules["no development or test fund"].all())
    b[FEATURES + [TARGET]] = numeric
    return accepted, b.loc[ok_rows, COLS], b.loc[~ok_rows], pd.DataFrame(checks, columns=["check", "passed", "detail"])


def psi(expected, actual, bins=10):
    e, a = expected.dropna(), actual.dropna()
    if len(e) == 0 or len(a) == 0:
        return np.nan
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return np.nan  # PSI is not informative for a constant reference
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_report(train, batch):
    rows = []
    for col in FEATURES + [TARGET]:
        v = psi(train[col], batch[col])
        rows.append({"feature": col, "psi": v,
                     "level": "unavailable" if pd.isna(v) else "notable" if v > PSI_LIMIT else "moderate" if v > 0.1 else "stable",
                     "missing_train_%": 100 * train[col].isna().mean(),
                     "missing_batch_%": 100 * batch[col].isna().mean()})
    return pd.DataFrame(rows)


def should_retrain(new_rows, drift):
    reasons = []
    if new_rows >= MIN_NEW_ROWS:
        reasons.append(f"{new_rows} new rows >= {MIN_NEW_ROWS}")
    notable = drift.loc[(drift["psi"] > PSI_LIMIT) & (drift["feature"] != TARGET), "feature"].tolist()
    if notable and new_rows >= MIN_NEW_ROWS // 2:
        reasons.append("notable input drift: " + ", ".join(notable))
    return bool(reasons), reasons or [f"only {new_rows} new rows; trigger not met"]


def service_check(bundle_dir, bodies, expected):
    # Reload just app.main so it reads MODEL_DIR again (same service as Week 10).
    import os
    from fastapi.testclient import TestClient
    import app.main as main
    old = os.environ.get("MODEL_DIR")
    os.environ["MODEL_DIR"] = str(Path(bundle_dir).resolve())
    try:
        importlib.reload(main)
        logging.getLogger("fund-api").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        with TestClient(main.app) as c:
            healthy = c.get("/health").json()["model_loaded"]
            times, got = [], []
            for b in bodies:
                t0 = time.perf_counter()
                r = c.post("/predict", json=b)
                times.append((time.perf_counter() - t0) * 1000)
                r.raise_for_status()
                got.append(r.json()["predicted_return"])
        return bool(healthy), float(np.max(np.abs(np.array(got) - expected))), float(np.percentile(times, 95))
    finally:
        if old is None:
            os.environ.pop("MODEL_DIR", None)
        else:
            os.environ["MODEL_DIR"] = old


def promotion_gate(v1_dir, v2_dir, dev):
    m1, p1, _ = load_bundle(v1_dir)
    m2, p2, _ = load_bundle(v2_dir)
    old, _ = evaluate(m1, p1, dev)
    new, _ = evaluate(m2, p2, dev)
    sample = dev.head(40)
    bodies = to_bodies(sample)
    _, diff_old, p95_old = service_check(v1_dir, bodies, predict(m1, p1, sample))
    healthy, diff, p95_new = service_check(v2_dir, bodies, predict(m2, p2, sample))
    assert diff_old < 1e-5, "Champion parity failed"
    return pd.DataFrame([
        ("artifact audit passes", audit_state_dict(m2.state_dict(), HIDDEN_SIZE)["ok"], "finite weights; expected shapes"),
        ("loads in existing service", healthy, "/health"),
        ("service = notebook (parity)", diff < 1e-5, f"max difference {diff:.2e}"),
        ("dev MAE <= champion + 0.2 pp", new["mae"] <= old["mae"] + GATE_TOLERANCE, f"{100*new['mae']:.3f} vs {100*old['mae']:.3f} pp"),
        ("dev RMSE <= champion + 0.2 pp", new["rmse"] <= old["rmse"] + GATE_TOLERANCE, f"{100*new['rmse']:.3f} vs {100*old['rmse']:.3f} pp"),
        ("p95 latency <= 1.5 x champion", p95_new <= 1.5 * max(p95_old, 1.0), f"{p95_new:.2f} vs {p95_old:.2f} ms")], columns=["check", "passed", "detail"])


def continuous_training_step(batch_file, base, dev, forbidden_ids, manifest, data_dir, v1_dir, v2_dir):
    # One call per incoming batch. No test data enters this function.
    name = Path(batch_file).stem
    if name in manifest:
        raise ValueError(f"Batch {name} was already processed. Do not rerun this cell.")
    batch = pd.read_csv(batch_file, dtype={ID: str, PERIOD: str})
    accepted_frames = [pd.read_csv(data_dir / "accepted" / f"{k}.csv", dtype={ID: str, PERIOD: str})
                       for k in manifest if k != "base"]
    known = set(keys(base))
    for df in accepted_frames:
        known.update(keys(df))
    ok, good, bad, checks = validate_batch(batch, set(base[ID]), forbidden_ids, known)
    report = {"batch": name, "accepted": ok, "checks": checks, "trigger": False, "retrained": False}
    if not ok:
        batch.to_csv(data_dir / "quarantine" / f"{name}.csv", index=False)
        report["reasons"] = ["batch rejected"]
        return report
    good.to_csv(data_dir / "accepted" / f"{name}.csv", index=False)
    if len(bad):
        bad.to_csv(data_dir / "quarantine" / f"{name}_rejected.csv", index=False)
    manifest[name] = {"rows": len(good), "fingerprint": fingerprint(good),
                      "source": "raw/MutualFunds.csv: historical aligned Q1 2020", "added": now()}
    new = pd.concat(accepted_frames + [good], ignore_index=True)
    drift = drift_report(base, new)
    trigger, reasons = should_retrain(len(new), drift)
    report.update(drift=drift, trigger=trigger, reasons=reasons, new_rows=len(new))
    if not trigger:
        return report
    extended = pd.concat([base, new], ignore_index=True)
    assert not keys(extended).duplicated().any()
    assert not set(extended[ID]) & forbidden_ids
    model, pre, seconds, history = train_model(extended)
    dev_metrics, _ = evaluate(model, pre, dev)
    template = json.loads((Path(v1_dir) / "metadata.json").read_text())
    package(model, pre, template, manifest, len(extended), dev_metrics, seconds, v2_dir)
    gate = promotion_gate(v1_dir, v2_dir, dev)
    report.update(retrained=True, dev=dev_metrics, train_rows=len(extended), train_seconds=seconds,
                  history=history, gate=gate, gate_passed=bool(gate["passed"].all()))
    return report
