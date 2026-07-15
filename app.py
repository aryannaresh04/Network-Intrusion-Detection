"""
Network Intrusion / Traffic Anomaly Detector -- detection API + triage backend.

Self-contained service: loads the trained model, scores traffic, exposes a
flagged-event feed with severity scoring, AND owns the analyst triage
workflow (assign / resolve / mark false-positive) with lightweight on-disk
persistence. The static/ dashboard (index.html) is a plain HTML/JS SPA that
talks to this API -- no external app layer required.

Run:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
  then open http://localhost:8000/  (serves the dashboard)

Key endpoints:
  GET  /flagged-traffic?limit=50&min_severity=medium   -> alert feed
  GET  /flagged-traffic/{event_id}                     -> single alert detail
  POST /flagged-traffic/{event_id}/triage               -> assign/resolve/false-positive/reopen
  GET  /stats                                           -> dashboard tile numbers
  POST /predict                                          -> score a single flow (manual/what-if)
  GET  /model-info                                       -> metrics.json contents (for an "About the model" panel)
  GET  /health                                            -> liveness check
"""
import random
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Optional

import joblib
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from columns import COLUMN_NAMES, CATEGORICAL_COLS, ATTACK_CATEGORY_MAP, CATEGORY_BASE_SEVERITY

MODEL_DIR = Path(__file__).parent / "model"
DATA_DIR = Path(__file__).parent / "data"
STATIC_DIR = Path(__file__).parent / "static"
TRIAGE_DB = Path(__file__).parent / "triage.db"

app = FastAPI(title="Network Intrusion / Traffic Anomaly Detector", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def dashboard():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    raise HTTPException(status_code=404, detail="dashboard not built yet")


# --------------------------------------------------------------- triage db
VALID_ACTIONS = {"assign", "resolve", "false_positive", "reopen", "escalate"}
ACTION_TO_STATUS = {
    "assign": "in_progress",
    "resolve": "resolved",
    "false_positive": "false_positive",
    "reopen": "open",
    "escalate": "escalated",
}


def _init_db():
    with closing(sqlite3.connect(TRIAGE_DB)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS triage (
                event_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'open',
                analyst TEXT,
                notes TEXT,
                updated_at INTEGER,
                history TEXT NOT NULL DEFAULT '[]'
            )
        """)
        conn.commit()


_init_db()


def _get_triage(event_id: str) -> dict:
    with closing(sqlite3.connect(TRIAGE_DB)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM triage WHERE event_id = ?", (event_id,)).fetchone()
    if not row:
        return {"status": "open", "analyst": None, "notes": None, "updated_at": None, "history": []}
    return {
        "status": row["status"], "analyst": row["analyst"], "notes": row["notes"],
        "updated_at": row["updated_at"], "history": json.loads(row["history"]),
    }


def _get_all_triage() -> dict:
    with closing(sqlite3.connect(TRIAGE_DB)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM triage").fetchall()
    return {r["event_id"]: {"status": r["status"], "analyst": r["analyst"],
                             "notes": r["notes"], "updated_at": r["updated_at"]} for r in rows}


def _set_triage(event_id: str, action: str, analyst: Optional[str], notes: Optional[str]) -> dict:
    current = _get_triage(event_id)
    new_status = ACTION_TO_STATUS[action]
    now = int(time.time())
    history = current["history"] + [{
        "action": action, "analyst": analyst, "notes": notes, "at": now,
        "previous_status": current["status"],
    }]
    with closing(sqlite3.connect(TRIAGE_DB)) as conn:
        conn.execute("""
            INSERT INTO triage (event_id, status, analyst, notes, updated_at, history)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(event_id) DO UPDATE SET
                status=excluded.status, analyst=excluded.analyst, notes=excluded.notes,
                updated_at=excluded.updated_at, history=excluded.history
        """, (event_id, new_status, analyst or current["analyst"], notes, now, json.dumps(history)))
        conn.commit()
    return _get_triage(event_id)

# ---------------------------------------------------------------- load model
clf = joblib.load(MODEL_DIR / "rf_classifier.joblib")
iso = joblib.load(MODEL_DIR / "iso_forest.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")
encoders = joblib.load(MODEL_DIR / "encoders.joblib")
FEATURE_COLS = encoders["feature_cols"]
with open(MODEL_DIR / "metrics.json") as f:
    MODEL_METRICS = json.load(f)

SEVERITY_ORDER = ["info", "low", "medium", "high", "critical"]


def severity_rank(sev: str) -> int:
    return SEVERITY_ORDER.index(sev) if sev in SEVERITY_ORDER else 0


# ------------------------------------------------------- simulated live feed
# NSL-KDD has no timestamps/IPs (it's pre-extracted connection-record data),
# so for the "live traffic feed" the dashboard polls, we replay held-out test
# rows through the model and synthesize plausible src/dst IPs + timestamps.
# This is clearly documented so it's never mistaken for the model faking
# results -- the CLASSIFICATION is real, only the IP/timestamp dressing is
# simulated to make it demoable as a "live" SOC feed.
_raw_feed_df = pd.read_csv(DATA_DIR / "KDDTest+.txt", names=COLUMN_NAMES).drop(
    columns=["difficulty"]
)
_raw_feed_df["true_category"] = _raw_feed_df["label"].map(ATTACK_CATEGORY_MAP).fillna("dos")
_raw_feed_df = _raw_feed_df.drop(columns=["label"])

_full = pd.get_dummies(_raw_feed_df.drop(columns=["true_category"]), columns=CATEGORICAL_COLS)
_full = _full.reindex(columns=FEATURE_COLS, fill_value=0)
_X_scaled = scaler.transform(_full)

_clf_pred = clf.predict(_X_scaled)
_clf_proba = clf.predict_proba(_X_scaled)
_clf_classes = list(clf.classes_)
_iso_pred = iso.predict(_X_scaled)          # -1 anomaly, 1 normal-like
_iso_score = -iso.decision_function(_X_scaled)  # higher = more anomalous


def _severity_for(category: str, confidence: float, iso_anomalous: bool, iso_score: float) -> str:
    base = CATEGORY_BASE_SEVERITY.get(category, "medium")
    rank = severity_rank(base)
    # bump severity up if the classifier is very confident, or if the
    # unsupervised detector independently agrees it's anomalous
    if confidence > 0.85:
        rank += 1
    if iso_anomalous and category != "normal":
        rank += 1
    if category == "normal" and iso_anomalous and iso_score > 0.15:
        # classifier says normal but isolation forest disagrees strongly ->
        # worth a human glance, but keep it low-key
        return "low"
    if category == "normal":
        return "info"
    rank = min(rank, len(SEVERITY_ORDER) - 1)
    return SEVERITY_ORDER[rank]


def _build_feed(seed: int = 42):
    rng = random.Random(seed)
    events = []
    for i in range(len(_raw_feed_df)):
        category = _clf_pred[i]
        confidence = float(_clf_proba[i][_clf_classes.index(category)])
        iso_anom = bool(_iso_pred[i] == -1)
        anomalous_flag = (category != "normal") or iso_anom
        severity = _severity_for(category, confidence, iso_anom, float(_iso_score[i]))
        events.append({
            "event_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"nid-{i}")),
            "row_index": i,
            "timestamp": int(time.time()) - rng.randint(0, 6 * 3600),  # spread over last 6h
            "src_ip": f"10.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}",
            "dst_ip": f"192.168.{rng.randint(0,20)}.{rng.randint(1,254)}",
            "protocol": _raw_feed_df.iloc[i]["protocol_type"],
            "service": _raw_feed_df.iloc[i]["service"],
            "predicted_category": category,
            "confidence": round(confidence, 4),
            "isolation_forest_anomalous": iso_anom,
            "isolation_forest_score": round(float(_iso_score[i]), 4),
            "is_flagged": bool(anomalous_flag),
            "severity": severity,
            "true_category_debug": _raw_feed_df.iloc[i]["true_category"],  # ground truth, for demo/validation only
        })
    return events


_FEED = _build_feed()
_FEED_BY_ID = {e["event_id"]: e for e in _FEED}


# --------------------------------------------------------------- API models
class FlowFeatures(BaseModel):
    """Raw NSL-KDD-style connection record for the /predict what-if endpoint."""
    duration: float = 0
    protocol_type: str = Field(..., examples=["tcp", "udp", "icmp"])
    service: str = Field(..., examples=["http", "ftp_data", "private"])
    flag: str = Field(..., examples=["SF", "S0", "REJ"])
    src_bytes: float = 0
    dst_bytes: float = 0
    land: int = 0
    wrong_fragment: int = 0
    urgent: int = 0
    hot: int = 0
    num_failed_logins: int = 0
    logged_in: int = 0
    num_compromised: int = 0
    root_shell: int = 0
    su_attempted: int = 0
    num_root: int = 0
    num_file_creations: int = 0
    num_shells: int = 0
    num_access_files: int = 0
    num_outbound_cmds: int = 0
    is_host_login: int = 0
    is_guest_login: int = 0
    count: int = 0
    srv_count: int = 0
    serror_rate: float = 0
    srv_serror_rate: float = 0
    rerror_rate: float = 0
    srv_rerror_rate: float = 0
    same_srv_rate: float = 0
    diff_srv_rate: float = 0
    srv_diff_host_rate: float = 0
    dst_host_count: int = 0
    dst_host_srv_count: int = 0
    dst_host_same_srv_rate: float = 0
    dst_host_diff_srv_rate: float = 0
    dst_host_same_src_port_rate: float = 0
    dst_host_srv_diff_host_rate: float = 0
    dst_host_serror_rate: float = 0
    dst_host_srv_serror_rate: float = 0
    dst_host_rerror_rate: float = 0
    dst_host_srv_rerror_rate: float = 0


class TriageAction(BaseModel):
    action: str = Field(..., description="assign|resolve|false_positive|reopen|escalate")
    analyst: Optional[str] = None
    notes: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "model_trained_at": MODEL_METRICS["trained_at"]}


@app.get("/model-info")
def model_info():
    return MODEL_METRICS


@app.post("/predict")
def predict(flow: FlowFeatures):
    row = pd.DataFrame([flow.model_dump()])
    row_enc = pd.get_dummies(row, columns=CATEGORICAL_COLS)
    row_enc = row_enc.reindex(columns=FEATURE_COLS, fill_value=0)
    X = scaler.transform(row_enc)

    category = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]
    confidence = float(proba[list(clf.classes_).index(category)])
    iso_anom = bool(iso.predict(X)[0] == -1)
    iso_score = float(-iso.decision_function(X)[0])
    severity = _severity_for(category, confidence, iso_anom, iso_score)

    return {
        "predicted_category": category,
        "confidence": round(confidence, 4),
        "class_probabilities": {c: round(float(p), 4) for c, p in zip(clf.classes_, proba)},
        "isolation_forest_anomalous": iso_anom,
        "isolation_forest_score": round(iso_score, 4),
        "is_flagged": bool(category != "normal" or iso_anom),
        "severity": severity,
    }


@app.get("/flagged-traffic")
def flagged_traffic(
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    min_severity: Optional[str] = Query(None, description="info|low|medium|high|critical"),
    category: Optional[str] = Query(None, description="normal|dos|probe|r2l|u2r"),
    status: Optional[str] = Query(None, description="open|in_progress|resolved|false_positive|escalated"),
    flagged_only: bool = Query(True),
):
    """Alert feed for the dashboard/triage queue, newest first, with each
    event's current triage status merged in."""
    events = _FEED
    if flagged_only:
        events = [e for e in events if e["is_flagged"]]
    if category:
        events = [e for e in events if e["predicted_category"] == category]
    if min_severity:
        min_rank = severity_rank(min_severity)
        events = [e for e in events if severity_rank(e["severity"]) >= min_rank]

    triage_map = _get_all_triage()
    enriched = []
    for e in events:
        t = triage_map.get(e["event_id"], {"status": "open", "analyst": None, "notes": None, "updated_at": None})
        enriched.append({**e, "triage": t})

    if status:
        enriched = [e for e in enriched if e["triage"]["status"] == status]

    enriched = sorted(enriched, key=lambda e: e["timestamp"], reverse=True)
    total = len(enriched)
    page = enriched[offset: offset + limit]
    return {"total": total, "limit": limit, "offset": offset, "events": page}


@app.get("/flagged-traffic/{event_id}")
def flagged_traffic_detail(event_id: str):
    event = _FEED_BY_ID.get(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="event_id not found")
    raw_row = _raw_feed_df.iloc[event["row_index"]].to_dict()
    return {**event, "raw_features": raw_row, "triage": _get_triage(event_id)}


@app.post("/flagged-traffic/{event_id}/triage")
def triage_event(event_id: str, action: TriageAction):
    if event_id not in _FEED_BY_ID:
        raise HTTPException(status_code=404, detail="event_id not found")
    if action.action not in VALID_ACTIONS:
        raise HTTPException(status_code=400, detail=f"action must be one of {sorted(VALID_ACTIONS)}")
    updated = _set_triage(event_id, action.action, action.analyst, action.notes)
    return {"event_id": event_id, **updated}


@app.get("/stats")
def stats():
    """Aggregate counts for dashboard stat tiles."""
    by_severity = {s: 0 for s in SEVERITY_ORDER}
    by_category = {}
    flagged_count = 0
    for e in _FEED:
        by_severity[e["severity"]] += 1
        by_category[e["predicted_category"]] = by_category.get(e["predicted_category"], 0) + 1
        if e["is_flagged"]:
            flagged_count += 1

    triage_map = _get_all_triage()
    by_status = {"open": 0, "in_progress": 0, "resolved": 0, "false_positive": 0, "escalated": 0}
    flagged_ids = {e["event_id"] for e in _FEED if e["is_flagged"]}
    for eid in flagged_ids:
        t = triage_map.get(eid)
        by_status[t["status"] if t else "open"] = by_status.get(t["status"] if t else "open", 0) + 1

    return {
        "total_events": len(_FEED),
        "flagged_events": flagged_count,
        "by_severity": by_severity,
        "by_category": by_category,
        "by_triage_status": by_status,
        "model_accuracy": MODEL_METRICS["accuracy"],
        "model_macro_f1": MODEL_METRICS["macro_f1"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
