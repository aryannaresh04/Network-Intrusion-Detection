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
agrees it's anomalous (`_severity_for()` in `app.py`). Two rules keep the
tiers meaningful rather than merely decorative:

- **Corroboration can raise priority but never manufacture a `critical`.**
  Model agreement is near-unconditional on the common classes (confidence
  >0.85 fires on 87% of DoS predictions; the isolation forest agrees on 88%
  of them), so letting agreement escalate DoS from its `high` base would put
  a quarter of all traffic in `critical`. That tier is reserved for
  categories whose *impact* is critical on its own — u2r, i.e. host
  compromise.
- **Isolation-forest-only detections land in the queue, not in `info`.**
  When the classifier says `normal` and only the anomaly detector objects,
  the event is tiered by anomaly score (`≥0.05` → `medium`, below → `low`).
  These are the novel-attack catches the layered design exists for, and 83%
  of them are real attacks — burying them in `info` would delete the second
  model's entire contribution from the analyst's view.

The resulting queue is a genuine ordering — precision falls monotonically as
you descend it:

| tier | events | share that are real attacks |
|---|---|---|
| critical | 2 | 50% |
| high | 5,842 | 98.9% |
| medium | 2,621 | 93.0% |
| low | 1,571 | 73.9% |
| info (not queued) | 12,508 | 27.7% |

## Results — and an honest read on them

```
              precision  recall  f1
dos                0.96    0.76 0.85
normal             0.63    0.97 0.77
probe              0.85    0.60 0.70
r2l                0.85    0.01 0.01
u2r                0.50    0.03 0.06
accuracy: 0.737   macro-F1: 0.478
```

The weak R2L/U2R recall isn't a tuning failure — it's the defining property
of NSL-KDD's test set. **17 of the fine-grained attack types in `KDDTest+`
never appear in `KDDTrain+` at all** (e.g. `httptunnel`, `snmpguess`,
`xlock`, `sqlattack`), and most of the R2L test traffic falls into exactly
that bucket. NSL-KDD was built this way on purpose, to test generalization
to unseen attack variants rather than memorization — which is also *why*
the IsolationForest is in the pipeline. Share of each true class that the
pipeline flags at all, classifier alone vs. both models combined:

| true class | classifier only | + isolation forest |
|---|---|---|
| dos | 77.2% | **89.7%** |
| probe | 66.3% | **98.0%** |
| u2r | 7.5% | **35.8%** |
| r2l | 0.7% | **9.9%** |
| normal (false flags) | 2.6% | 6.8% |

That's a legitimate talking point for a report or interview: a single
supervised classifier plateaus on novel attack variants, and layering an
unsupervised detector recovers real signal for the cost of roughly 4 points
of extra false-flagging on normal traffic. R2L is the honest exception — it
stays near-blind either way, because that's where almost all of the 17
never-before-seen attack types land.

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
- `min_severity=low` is a safe default filter: every flagged event now sits
  at `low` or above, so filtering the queue no longer silently discards the
  ~2,000 real attacks that only the isolation forest catches. The `info`
  tier holds exactly the events neither model objected to, and is excluded
  from the queue by `flagged_only` anyway.
- Roughly 28% of `info` events are in fact attacks that **both** models
  missed. No severity rule can recover those; they're the pipeline's real
  false-negative floor and worth stating plainly rather than hiding.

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
