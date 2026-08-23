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
from typing import Literal, Optional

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
# The dashboard is served from this same origin, so it needs no CORS grant at
# all; this list exists only for running the static page from a separate dev
# server. It is deliberately NOT "*" -- the triage endpoints change state and
# carry no authentication, so a wildcard would let any page the analyst has
# open drive the alert queue.
ALLOWED_ORIGINS = [
    "http://localhost:8000", "http://127.0.0.1:8000",
    "http://localhost:5173", "http://127.0.0.1:5173",
]
app.add_middleware(
    CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"],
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


DEFAULT_TRIAGE = {"status": "open", "analyst": None, "notes": None, "updated_at": None, "history": []}


def _row_to_triage(row) -> dict:
    if not row:
        return dict(DEFAULT_TRIAGE)
    return {
        "status": row["status"], "analyst": row["analyst"], "notes": row["notes"],
        "updated_at": row["updated_at"], "history": json.loads(row["history"]),
    }


def _get_triage(event_id: str) -> dict:
    with closing(sqlite3.connect(TRIAGE_DB)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM triage WHERE event_id = ?", (event_id,)).fetchone()
    return _row_to_triage(row)


def _get_all_triage() -> dict:
    with closing(sqlite3.connect(TRIAGE_DB)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM triage").fetchall()
    return {r["event_id"]: {"status": r["status"], "analyst": r["analyst"],
                             "notes": r["notes"], "updated_at": r["updated_at"]} for r in rows}


def _set_triage(event_id: str, action: str, analyst: Optional[str], notes: Optional[str]) -> dict:
    """Append one triage action. The read of the existing history and the write
    of the extended history happen inside a single BEGIN IMMEDIATE transaction:
    two analysts acting on the same alert at once would otherwise both read the
    same history, and whichever wrote second would silently drop the other's
    entry."""
    new_status = ACTION_TO_STATUS[action]
    now = int(time.time())
    with closing(sqlite3.connect(TRIAGE_DB, timeout=10, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT * FROM triage WHERE event_id = ?", (event_id,)).fetchone()
            current = _row_to_triage(row)
            history = current["history"] + [{
                "action": action, "analyst": analyst, "notes": notes, "at": now,
                "previous_status": current["status"],
            }]
            # The history entry above records exactly what THIS action supplied;
            # the current-state columns carry the last known values forward, so
            # resolving an alert without retyping the notes doesn't blank them.
            merged_analyst = analyst or current["analyst"]
            merged_notes = notes or current["notes"]
            conn.execute("""
                INSERT INTO triage (event_id, status, analyst, notes, updated_at, history)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    status=excluded.status, analyst=excluded.analyst, notes=excluded.notes,
                    updated_at=excluded.updated_at, history=excluded.history
            """, (event_id, new_status, merged_analyst, merged_notes, now, json.dumps(history)))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return _row_to_triage(
            conn.execute("SELECT * FROM triage WHERE event_id = ?", (event_id,)).fetchone()
        )

# ---------------------------------------------------------------- load model
clf = joblib.load(MODEL_DIR / "rf_classifier.joblib")
iso = joblib.load(MODEL_DIR / "iso_forest.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")
encoders = joblib.load(MODEL_DIR / "encoders.joblib")
FEATURE_COLS = encoders["feature_cols"]

# The categorical values the model was actually trained on, recovered from the
# one-hot column names (e.g. "service_http" -> service accepts "http"). A value
# outside these sets one-hot-encodes to all zeros, which the model happily
# scores as ordinary traffic -- so /predict has to say when that has happened
# instead of returning a confident-looking "normal".
KNOWN_CATEGORICAL_VALUES = {
    col: {c[len(col) + 1:] for c in FEATURE_COLS if c.startswith(col + "_")}
    for col in CATEGORICAL_COLS
}
with open(MODEL_DIR / "metrics.json") as f:
    MODEL_METRICS = json.load(f)

SEVERITY_ORDER = ["info", "low", "medium", "high", "critical"]

# Closed vocabularies for the query filters. Declaring them as Literals makes
# FastAPI reject a typo'd or wrong-case value with a 422 instead of letting it
# fall through to a no-op filter.
SeverityName = Literal["info", "low", "medium", "high", "critical"]
CategoryName = Literal["normal", "dos", "probe", "r2l", "u2r"]
StatusName = Literal["open", "in_progress", "resolved", "false_positive", "escalated"]


def severity_rank(sev: str) -> int:
    """Rank of a severity tier. Raises on an unknown tier rather than
    returning 0 -- a filter that silently degrades to "info" (i.e. to no
    filtering at all) is worse than one that errors, because the analyst
    sees a full feed and believes it is a filtered one."""
    try:
        return SEVERITY_ORDER.index(sev)
    except ValueError:
        raise ValueError(f"unknown severity {sev!r}; expected one of {SEVERITY_ORDER}") from None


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
_raw_feed_df["true_category"] = _raw_feed_df["label"].map(ATTACK_CATEGORY_MAP)
_unmapped_labels = sorted(_raw_feed_df.loc[_raw_feed_df["true_category"].isna(), "label"].unique())
if _unmapped_labels:
    raise ValueError(
        f"labels missing from ATTACK_CATEGORY_MAP: {_unmapped_labels}. "
        "Add them to columns.py -- silently bucketing them would misreport "
        "the ground truth shown as true_category_debug."
    )
_raw_feed_df = _raw_feed_df.drop(columns=["label"])

_full = pd.get_dummies(_raw_feed_df.drop(columns=["true_category"]), columns=CATEGORICAL_COLS)
_full = _full.reindex(columns=FEATURE_COLS, fill_value=0)
_X_scaled = scaler.transform(_full)

_clf_pred = clf.predict(_X_scaled)
_clf_proba = clf.predict_proba(_X_scaled)
_clf_classes = list(clf.classes_)
_iso_pred = iso.predict(_X_scaled)          # -1 anomaly, 1 normal-like
_iso_score = -iso.decision_function(_X_scaled)  # higher = more anomalous


# Severity tuning constants, set from the measured score distributions on
# this feed rather than by eye -- see the comments on each.

# Corroboration between the two models can raise an alert's priority, but it
# must not be able to MANUFACTURE a "critical". That tier is reserved for
# categories whose impact is critical on its own (u2r = host compromise).
# Without this ceiling, dos (base "high") plus the bump below collapses ~25%
# of all traffic into "critical" and the tier stops being an ordering at all.
MAX_CORROBORATED_RANK = 3  # "high"

# Confidence alone is a weak discriminator here (>0.85 fires on ~87% of dos
# and ~84% of probe predictions), so it only earns a bump when the isolation
# forest independently agrees -- and it costs a rank when the call is marginal.
HIGH_CONFIDENCE = 0.85
LOW_CONFIDENCE = 0.5

# Isolation-forest anomaly scores on this feed span roughly 0.00-0.11
# (p99 = 0.109), so any threshold above that range silently disables the
# iso-only tier entirely. Measured precision of iso-only detections by band:
#   score <  0.05 -> 70.3% are real attacks (n=1272)
#   score >= 0.05 -> 97.2% are real attacks (n=1115)
ISO_STRONG_SCORE = 0.05


def _severity_for(category: str, confidence: float, iso_anomalous: bool, iso_score: float) -> str:
    if category == "normal":
        # The classifier sees nothing here, so the isolation forest is the only
        # signal -- these are the novel-attack detections the layered pipeline
        # exists to catch, and ~83% of them are real attacks on this feed. They
        # belong in the triage queue, not buried in "info" where the standard
        # min_severity filter drops them.
        if not iso_anomalous:
            return "info"
        return "medium" if iso_score >= ISO_STRONG_SCORE else "low"

    rank = severity_rank(CATEGORY_BASE_SEVERITY.get(category, "medium"))
    if confidence < LOW_CONFIDENCE:
        # marginal classification -> still queue it, but lower down
        rank -= 1
    elif confidence >= HIGH_CONFIDENCE and iso_anomalous and rank < MAX_CORROBORATED_RANK:
        # both models independently agree, and the bump stays under the ceiling
        rank += 1
    # a predicted attack is never "info", however marginal the call
    return SEVERITY_ORDER[max(1, min(rank, len(SEVERITY_ORDER) - 1))]


def _build_feed(seed: int = 42):
    rng = random.Random(seed)
    # Pull the columns out once. Indexing the DataFrame per row inside the loop
    # costs ~3 lookups x 22.5k rows for no benefit.
    protocols = _raw_feed_df["protocol_type"].tolist()
    services = _raw_feed_df["service"].tolist()
    true_cats = _raw_feed_df["true_category"].tolist()
    class_index = {c: j for j, c in enumerate(_clf_classes)}

    events = []
    for i in range(len(_raw_feed_df)):
        category = _clf_pred[i]
        confidence = float(_clf_proba[i][class_index[category]])
        iso_anom = bool(_iso_pred[i] == -1)
        anomalous_flag = (category != "normal") or iso_anom
        severity = _severity_for(category, confidence, iso_anom, float(_iso_score[i]))
        events.append({
            "event_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"nid-{i}")),
            "row_index": i,
            # Stored as an age, not a fixed instant: the dashboard advertises a
            # LIVE FEED, so the window has to slide with the clock instead of
            # freezing at whenever the process happened to start. The absolute
            # `timestamp` is materialised per request in _event_view().
            "age_seconds": rng.randint(0, 6 * 3600),  # spread over the last 6h
            "src_ip": f"10.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}",
            "dst_ip": f"192.168.{rng.randint(0,20)}.{rng.randint(1,254)}",
            "protocol": protocols[i],
            "service": services[i],
            "predicted_category": category,
            "confidence": round(confidence, 4),
            "isolation_forest_anomalous": iso_anom,
            "isolation_forest_score": round(float(_iso_score[i]), 4),
            "is_flagged": bool(anomalous_flag),
            "severity": severity,
            "true_category_debug": true_cats[i],  # ground truth, for demo/validation only
        })
    return events


def _event_view(event: dict, now: Optional[int] = None) -> dict:
    """Public shape of a feed event: the stored age becomes a wall-clock
    timestamp relative to the moment of the request."""
    now = int(time.time()) if now is None else now
    return {**event, "timestamp": now - event["age_seconds"]}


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
    payload = flow.model_dump()
    # Flag unrecognised categoricals before scoring. This is not an error --
    # a service the model has never seen is exactly the kind of thing that
    # shows up in real traffic -- but the resulting score is unreliable and
    # the caller must not read it as a clean bill of health.
    unknown = {
        col: payload[col]
        for col in CATEGORICAL_COLS
        if payload[col] not in KNOWN_CATEGORICAL_VALUES[col]
    }
    row = pd.DataFrame([payload])
    row_enc = pd.get_dummies(row, columns=CATEGORICAL_COLS)
    row_enc = row_enc.reindex(columns=FEATURE_COLS, fill_value=0)
    X = scaler.transform(row_enc)

    category = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]
    confidence = float(proba[list(clf.classes_).index(category)])
    iso_anom = bool(iso.predict(X)[0] == -1)
    iso_score = float(-iso.decision_function(X)[0])
    severity = _severity_for(category, confidence, iso_anom, iso_score)

    warnings = []
    if unknown:
        warnings.append(
            "unrecognised categorical value(s) " +
            ", ".join(f"{k}={v!r}" for k, v in sorted(unknown.items())) +
            " encoded as all-zero; treat this score as unreliable"
        )

    return {
        "predicted_category": category,
        "confidence": round(confidence, 4),
        "class_probabilities": {c: round(float(p), 4) for c, p in zip(clf.classes_, proba)},
        "isolation_forest_anomalous": iso_anom,
        "isolation_forest_score": round(iso_score, 4),
        "is_flagged": bool(category != "normal" or iso_anom),
        "severity": severity,
        "unknown_categorical_values": unknown,
        "warnings": warnings,
    }


@app.get("/flagged-traffic")
def flagged_traffic(
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    min_severity: Optional[SeverityName] = Query(None, description="info|low|medium|high|critical"),
    category: Optional[CategoryName] = Query(None, description="normal|dos|probe|r2l|u2r"),
    status: Optional[StatusName] = Query(None, description="open|in_progress|resolved|false_positive|escalated"),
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
    now = int(time.time())
    enriched = []
    for e in events:
        t = triage_map.get(e["event_id"], {"status": "open", "analyst": None, "notes": None, "updated_at": None})
        enriched.append({**_event_view(e, now), "triage": t})

    if status:
        enriched = [e for e in enriched if e["triage"]["status"] == status]

    # smallest age == most recent
    enriched = sorted(enriched, key=lambda e: e["age_seconds"])
    total = len(enriched)
    page = enriched[offset: offset + limit]
    return {"total": total, "limit": limit, "offset": offset, "events": page}


@app.get("/flagged-traffic/{event_id}")
def flagged_traffic_detail(event_id: str):
    event = _FEED_BY_ID.get(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="event_id not found")
    raw_row = _raw_feed_df.iloc[event["row_index"]].to_dict()
    return {**_event_view(event), "raw_features": raw_row, "triage": _get_triage(event_id)}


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
