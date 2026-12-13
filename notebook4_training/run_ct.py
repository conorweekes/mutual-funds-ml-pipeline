"""Additional implementation: run the existing training functions on GitHub."""
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

WORK = Path(os.environ.get("CT_OUTPUT", "/tmp/mutual_funds_ct")).resolve()
INPUT = Path("ci_inputs").resolve()
WORK.mkdir()
BASE_DIR = INPUT / "base"
with zipfile.ZipFile(INPUT / "base.zip") as z:
    z.extractall(BASE_DIR)
# Use the API code checked out from GitHub, not an archived copy of the code.
sys.path.insert(0, str(Path("notebook2_service").resolve()))
from continuous_training import *

base = pd.read_csv(BASE_DIR / "base.csv", dtype={ID: str, PERIOD: str}, float_precision="round_trip")
dev = pd.read_csv(BASE_DIR / "dev.csv", dtype={ID: str, PERIOD: str}, float_precision="round_trip")
forbidden_ids = set(json.loads((BASE_DIR / "forbidden_ids.json").read_text()))
baseline = json.loads((BASE_DIR / "baseline_manifest.json").read_text())
assert fingerprint(base) == baseline["base_fingerprint"]
assert fingerprint(dev) == baseline["dev_fingerprint"]
assert not set(base[ID]) & forbidden_ids
assert set(dev[ID]).issubset(forbidden_ids)
v1 = Path("notebook2_service/model_bundle").resolve()
model, pre, meta = load_bundle(v1)
assert meta["model_version"] == "1.0.0"
assert meta["artifact"]["model_sha256"] == baseline["model_sha256"]
assert meta["artifact"]["preprocessing_sha256"] == baseline["preprocessing_sha256"]
v1_dev, _ = evaluate(model, pre, dev)
assert abs(v1_dev["mae"] - meta["evaluation"]["dev_mae"]) < 1e-6

# The state remembers accepted data, checked files and the last training attempt.
STATE = WORK / "state"
STATE.mkdir()
if (INPUT / "state.zip").exists():
    with zipfile.ZipFile(INPUT / "state.zip") as z:
        z.extractall(STATE)
    state = json.loads((STATE / "state.json").read_text())
    assert state["baseline"] == baseline, "State belongs to a different baseline"
else:
    state = {"baseline": baseline, "processed": {}, "manifest": {},
             "last_trained_rows": 0, "last_candidate": None}
accepted = STATE / "accepted"
accepted.mkdir(exist_ok=True)
quarantine = WORK / "quarantine"
quarantine.mkdir()
manifest = state["manifest"]

# Read previously accepted data, and verify its integrity before reusing it.
frames = []
known_keys = set(keys(base))
for name, entry in manifest.items():
    df = pd.read_csv(accepted / f"{name}.csv", dtype={ID: str, PERIOD: str}, float_precision="round_trip")
    assert fingerprint(df) == entry["fingerprint"] and len(df) == entry["rows"]
    assert not set(keys(df)) & known_keys
    assert not set(df[ID]) & forbidden_ids
    known_keys.update(keys(df))
    frames.append(df)
assert 0 <= state["last_trained_rows"] <= sum(len(df) for df in frames)

# Validate only batches that have not already been checked.
reports = []
new_files = 0
for batch in sorted((INPUT / "incoming").glob("*.csv")):
    name = batch.stem
    digest = sha256(batch)
    if name in state["processed"]:
        assert state["processed"][name]["sha256"] == digest, "Use a new name for corrected data"
        reports.append({"batch": name, "status": "already checked"})
        continue
    new_files += 1
    df = pd.read_csv(batch, dtype={ID: str, PERIOD: str})
    ok, good, bad, checks = validate_batch(df, set(base[ID]), forbidden_ids, known_keys)
    checks.to_csv(WORK / f"validation_{name}.csv", index=False)
    if ok:
        good.to_csv(accepted / f"{name}.csv", index=False)
        manifest[name] = {"rows": len(good), "fingerprint": fingerprint(good)}
        frames.append(good)
        known_keys.update(keys(good))
        if len(bad):
            bad.to_csv(quarantine / f"{name}_rejected.csv", index=False)
    else:
        df.to_csv(quarantine / f"{name}.csv", index=False)
    status = "accepted" if ok else "rejected"
    state["processed"][name] = {"sha256": digest, "status": status}
    reports.append({"batch": name, "status": status, "accepted_rows": len(good) if ok else 0})

# Apply the same trigger to records added since the last training attempt.
# All accepted records are still included when training actually happens.
extra = pd.concat(frames, ignore_index=True) if frames else base.iloc[:0].copy()
pending = extra.iloc[state["last_trained_rows"]:]
trigger = False
reasons = ["No new accepted rows"]
if len(pending):
    drift = drift_report(base, pending)
    drift.to_csv(WORK / "drift.csv", index=False)
    trigger, reasons = should_retrain(len(pending), drift)

summary = {"baseline_dev": v1_dev, "batches": reports, "new_files": new_files,
           "accepted_rows_total": len(extra), "pending_rows": len(pending),
           "retrained": False, "trigger_reasons": reasons,
           "decision": "No retraining; keep approved v1", "final_test_evaluated": False,
           "last_candidate": state["last_candidate"]}

if trigger:
    import mlflow
    from mlflow import MlflowClient
    from importlib.metadata import version

    extended = pd.concat([base, extra], ignore_index=True)
    assert not keys(extended).duplicated().any()
    assert not set(extended[ID]) & forbidden_ids
    candidate = WORK / "candidate"
    new_model, new_pre, seconds, history = train_model(extended)
    metrics, _ = evaluate(new_model, new_pre, dev)
    package(new_model, new_pre, meta, ["base"] + list(manifest), len(extended), metrics, seconds, candidate)
    # Each candidate has a unique ID, even though the architecture is unchanged.
    release = "1.1.0-ct." + os.environ.get("GITHUB_RUN_ID", "local") + "." + os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    metadata_path = candidate / "metadata.json"
    candidate_meta = json.loads(metadata_path.read_text())
    candidate_meta["model_version"] = release
    metadata_path.write_text(json.dumps(candidate_meta, indent=2))
    gate = promotion_gate(v1, candidate, dev)
    passed = bool(gate["passed"].all())
    gate.to_csv(WORK / "promotion_gate.csv", index=False)
    pd.DataFrame(history).to_csv(WORK / "training_loss.csv", index=False)

    # Keep a registry and artifacts for this training run; no live aliases are changed.
    mlflow.set_tracking_uri(f"sqlite:///{WORK / 'mlflow.db'}")
    mlflow.set_registry_uri(mlflow.get_tracking_uri())
    exp = mlflow.create_experiment("fund-ct", artifact_location=(WORK / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp)
    client = MlflowClient()
    registered = "mutual-funds-return-predictor"
    client.create_registered_model(registered)

    def register(bundle, values, role, rows):
        with mlflow.start_run(run_name=role) as run:
            mlflow.log_params({"train_rows": rows, "hidden_size": HIDDEN_SIZE, "epochs": EPOCHS,
                               "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED})
            mlflow.log_metrics({f"dev_{k}": v for k, v in values.items()})
            mlflow.set_tags({"source_week12_backup": baseline["source_week12_backup"],
                             "dev_fingerprint": baseline["dev_fingerprint"],
                             "decision": "human review only", "role": role})
            if role == "challenger":
                mlflow.log_param("data_versions", ",".join(["base"] + list(manifest)))
                mlflow.log_metric("train_seconds", seconds)
                mlflow.set_tag("gate", "passed" if passed else "failed")
                for row in history:
                    mlflow.log_metric("train_loss", row["train_loss"], step=row["epoch"])
                candidate_meta["training"]["mlflow_run_id"] = run.info.run_id
                metadata_path.write_text(json.dumps(candidate_meta, indent=2))
            mlflow.log_artifacts(str(bundle), artifact_path="bundle")
            source = run.info.artifact_uri + "/bundle"
            run_id = run.info.run_id
        mv = client.create_model_version(registered, source=source, run_id=run_id)
        client.set_registered_model_alias(registered, role, mv.version)
        return {"registry_version": str(mv.version), "run_id": run_id}

    reference = register(v1, v1_dev, "champion", len(base))
    challenger = register(candidate, metrics, "challenger", len(extended))
    archive_uri = os.environ.get("CT_RESULT_URI", "local results")
    state["last_trained_rows"] = len(extra)
    state["last_candidate"] = {"version": release, "archive": archive_uri, "run_id": challenger["run_id"]}
    summary.update(retrained=True, candidate_dev=metrics, gate_passed=passed,
                   train_rows=len(extended), champion_reference=reference, challenger=challenger,
                   last_candidate=state["last_candidate"],
                   decision="Await human review; no promotion" if passed else "Gate failed; keep approved v1")
    (WORK / "MODEL_CARD_CT.md").write_text(
        f"# Candidate {release}\n\nMLflow run: {challenger['run_id']}\nEvidence: {archive_uri}\n"
        f"Training rows: {len(extended)}\nDevelopment metrics: {metrics}\nGate passed: {passed}\n"
        f"Decision: {summary['decision']}\nHistorical Q1 2020 simulation; not live data or investment advice.\n")
    packages = ["torch", "numpy", "pandas", "scikit-learn", "mlflow", "fastapi", "pydantic", "uvicorn", "httpx", "requests"]
    (WORK / "environment.txt").write_text("\n".join(f"{p}=={version(p)}" for p in packages))
    (WORK / "RESTORE_MLFLOW.txt").write_text(
        f"Extract this run archive into {WORK} and install the recorded versions.\n"
        f"Run mlflow ui --backend-store-uri sqlite:///{WORK / 'mlflow.db'}\n"
        "The champion alias is a reference in this isolated registry, not a deployment.\n")

# Save the new state only after the workflow has produced its evidence.
(STATE / "state.json").write_text(json.dumps(state, indent=2))
(WORK / "summary.json").write_text(json.dumps(summary, indent=2))
(WORK / "state_changed.txt").write_text("yes" if new_files or trigger else "no")
# Do not print raw data, private identifiers or per-fund errors in public Actions logs.
print("New files:", new_files, "| Retrained:", summary["retrained"])
print("Decision:", summary["decision"])
