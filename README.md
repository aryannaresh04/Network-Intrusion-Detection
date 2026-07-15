# Network Intrusion / Traffic Anomaly Detector

A self-contained SOC-style triage tool: a trained classifier flags suspicious
network traffic, a FastAPI backend serves the alert feed and severity scores,
and a single-page dashboard gives an analyst a queue to assign/resolve/mark
false-positive.

```
nid_project/
├── data/                  NSL-KDD train/test sets
├── columns.py             feature schema + attack-category mapping
├── train_model.py         trains the models, writes ./model/
├── model/                 trained artifacts + metrics.json (generated)
├── app.py                 FastAPI backend (detection API + triage workflow)
├── static/index.html      triage dashboard (served at http://localhost:8000/)
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt --break-system-packages   # drop the flag if not needed on your machine
python3 train_model.py        # trains + saves the model (~30s)
uvicorn app:app --reload      # serves API + dashboard at http://localhost:8000/
```

Open **http://localhost:8000/** for the dashboard. API docs (auto-generated
by FastAPI) are at **http://localhost:8000/docs**.

## How detection works

**Dataset:** NSL-KDD (125,973 train / 22,544 test connection records, 41
features, 5 classes: `normal`, `dos`, `probe`, `r2l`, `u2r`). Chosen over
CICIDS2017 for this MVP because it's pre-labeled, small enough to iterate on
quickly, and is the standard academic benchmark for this exact problem — the
`data-analysis`-scale version (CICIDS2017 flow extraction from your home lab
with CICFlowMeter/Zeek) is a natural "v2" if you want to extend this later
with your own captured traffic.

**Two models, deliberately layered:**

1. **RandomForestClassifier** (`class_weight="balanced"`, 200 trees) —
   supervised multi-class classifier. This is the primary signal and it's
   explainable via `feature_importances_`, which matters for a SOC analyst
   who needs to know *why* something was flagged, not just that it was.
2. **IsolationForest**, trained only on `normal` traffic — an unsupervised
   anomaly detector that acts as a zero-day/novel-attack safety net. An
   event is flagged if *either* model considers it suspicious.

**Severity** is a heuristic combining the predicted attack category, the
classifier's confidence, and whether the isolation forest independently
agrees it's anomalous (`_severity_for()` in `app.py`) — critical/high/medium
map roughly to u2r/dos/r2l base severity, bumped or dropped based on model
agreement and confidence.

## Results — and an honest read on them

```
              precision  recall  f1
dos              0.96     0.76   0.85
normal           0.63     0.97   0.77
probe            0.85     0.60   0.70
r2l              0.81     0.00   0.01
u2r              0.33     0.01   0.03
accuracy: 0.737   macro-F1: 0.472
```

The weak R2L/U2R recall isn't a tuning failure — it's the defining property
of NSL-KDD's test set. **17 of the fine-grained attack types in `KDDTest+`
never appear in `KDDTrain+` at all** (e.g. `httptunnel`, `snmpguess`,
`xlock`, `sqlattack`), and most of the R2L test traffic falls into exactly
that bucket. NSL-KDD was built this way on purpose, to test generalization
to unseen attack variants rather than memorization — which is also *why*
the IsolationForest is in the pipeline: combining both models raises U2R
recall from 6%→34% and DoS/Probe into the high 80s/90s (see
`model/metrics.json` and the recall check in git history / rerun
`train_model.py` to reproduce). That's a legitimate talking point for a
report or interview: a single supervised classifier plateaus on novel
attack variants; layering an unsupervised detector recovers real signal.

## API reference

| Endpoint | Purpose |
|---|---|
| `GET /flagged-traffic` | Alert feed. Filters: `min_severity`, `category`, `status`, `flagged_only` |
| `GET /flagged-traffic/{id}` | Full detail incl. raw connection features + triage history |
| `POST /flagged-traffic/{id}/triage` | `{"action": "assign\|resolve\|false_positive\|reopen\|escalate", "analyst": "...", "notes": "..."}` |
| `GET /stats` | Dashboard tile numbers (severity/category/triage-status breakdowns) |
| `POST /predict` | Score a single hand-built connection record (what-if / manual entry) |
| `GET /model-info` | Full `metrics.json` (accuracy, confusion matrix, feature importances) |

Triage state persists to `triage.db` (SQLite, created on first run).

## Notes / things to know before you demo this

- NSL-KDD has no timestamps or IP addresses (it's pre-extracted connection
  records, not raw packet captures), so the "live feed" replays the held-out
  test set through the model and synthesizes plausible IPs/timestamps for
  display. **The classification itself is real** — only the IP/timestamp
  dressing is simulated. This is called out in `app.py`'s comments so it's
  never confused with the model faking results.
- `true_category_debug` is included in each event for your own
  validation/demo purposes — strip it before showing this to anyone you'd
  want to blind-test.
- The "Info" severity tier is intentionally noisy (~2,400 events where the
  isolation forest mildly disagrees with a "normal" classification but not
  enough to matter) — default to filtering `min_severity=low` or higher for
  a usable triage queue; that's what the noise-vs-signal tradeoff looks like
  in a real SOC feed.

## Extending this

- Swap in CICIDS2017 flow data from your home lab (CICFlowMeter/Zeek output
  is flow-based, similar shape to NSL-KDD's 41 features) to test on traffic
  you've actually generated rather than a canned dataset.
- Add a `/model/retrain` endpoint that ingests newly-labeled triage
  decisions (`false_positive` triage actions) as training feedback —
  active-learning loop.
- Swap RandomForest for a small autoencoder (reconstruction-error-based
  anomaly score) if you want the "deep learning" angle for the write-up
  instead of the classical-ML one.
