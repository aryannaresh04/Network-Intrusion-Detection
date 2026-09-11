# Network Intrusion Detection — SOC Triage Tool

An intrusion detection system that flags suspicious network traffic with two
complementary ML models, ranks what it finds by severity, and hands it to an
analyst in a triage dashboard where alerts can be assigned, resolved, escalated,
or marked as false positives.

The detection half is the part everyone builds. The triage half is the part that
makes it feel like an actual tool, so I built both.

<p>
  <img alt="Python 3" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-persistence-003B57?logo=sqlite&logoColor=white">
</p>

<!-- Add a dashboard screenshot here. It's the single best thing you can add to
     this page for anyone skimming:
     ![Triage dashboard](docs/dashboard.png)
-->

---

## Running it locally

```bash
pip install -r requirements.txt
python3 train_model.py        # trains both models, writes ./model/  (~30s)
uvicorn app:app --reload      # API + dashboard on :8000
```

Then open http://localhost:8000/ for the dashboard, or
http://localhost:8000/docs for the auto-generated API reference.

There's nothing to configure. No database to set up, no external services.
Triage state goes into a local SQLite file that gets created on first run.

---

## How it's put together

```
├── data/                  NSL-KDD train/test splits
├── columns.py             Feature schema + attack-category mapping
├── train_model.py         Trains both models, writes ./model/
├── model/                 Trained artifacts + metrics.json  (generated)
├── app.py                 FastAPI backend: detection API + triage workflow
├── static/index.html      Single-page triage dashboard
└── requirements.txt
```

Every connection record goes through both models at once, and their two opinions
get combined into a single severity score:

```
                   Connection record
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
       RandomForest               IsolationForest
       (supervised)               (unsupervised)
             │                           │
   category + confidence           anomaly score
             │                           │
             └─────────────┬─────────────┘
                           ▼
                   severity scoring
                           │
                           ▼
                     triage queue ──────► SQLite triage state
```

Built with Python, scikit-learn, FastAPI, Pydantic, SQLite, and a plain JS
front end with no framework.

---

## The two models, and why there are two

I trained on **NSL-KDD**: 125,973 training records and 22,544 test records, 41
features each, with the fine-grained attack labels collapsed into five classes
(`normal`, `dos`, `probe`, `r2l`, `u2r`). It's the standard benchmark for this
problem, it comes labeled, and it's small enough to retrain in about thirty
seconds while iterating.

**The RandomForest** (200 trees, `class_weight="balanced"`) is the main signal.
I picked it over something with a higher ceiling because it can tell you which
features drove a decision through `feature_importances_`. An analyst staring at
an alert needs to know why it fired, and a model that can't answer that is
hard to act on. The class weighting isn't optional either: U2R has around 50
training samples sitting next to 67,000 normal ones.

**The IsolationForest** only ever sees normal traffic during training. That's the
point. It learns what ordinary looks like and objects to anything that doesn't
match, which catches attacks the classifier has no template for. If either model
objects to a record, it lands in the queue.

### Getting severity right took a couple of tries

Severity comes from the predicted category, the classifier's confidence, and
whether the isolation forest independently agrees (`_severity_for()` in
`app.py`). Two of the rules in there exist because the obvious version didn't
work:

The first is that agreement between the models can bump something up a tier, but
it can never create a `critical`. When I first wired it up, agreement turned out
to be nearly unconditional on the common classes. Confidence above 0.85 fires on
87% of DoS predictions, and the isolation forest agrees on 88% of those. Letting
that escalate DoS off its `high` baseline dumped about a quarter of all traffic
into `critical`, which makes the tier meaningless. Now `critical` is reserved for
categories that are critical on their own merits, which really just means U2R,
since that's host compromise.

The second is about what happens when the classifier says `normal` and only the
isolation forest disagrees. Those could easily be dismissed as noise, but 83% of
them turn out to be real attacks. They're exactly what the second model is there
for. So instead of dropping them into `info` where the default filter would hide
them, they get tiered by anomaly score: `≥0.05` becomes `medium`, anything below
becomes `low`.

The result is a queue that's actually ordered. Precision drops steadily as you
work your way down it:

| Tier | Events | Share that are real attacks |
|---|---:|---:|
| `critical` | 2 | 50.0% |
| `high` | 5,842 | 98.9% |
| `medium` | 2,621 | 93.0% |
| `low` | 1,571 | 73.9% |
| `info` *(not queued)* | 12,508 | 27.7% |

---

## Results

```
              precision  recall    f1
dos                0.96    0.76  0.85
normal             0.63    0.97  0.77
probe              0.85    0.60  0.70
r2l                0.85    0.01  0.01
u2r                0.50    0.03  0.06

accuracy: 0.737    macro-F1: 0.478
```

### What the second model adds

Here's how much of each attack class gets flagged at all, with the classifier
alone versus both models together:

| True class | Classifier only | + IsolationForest |
|---|---:|---:|
| `dos` | 77.2% | **89.7%** |
| `probe` | 66.3% | **98.0%** |
| `u2r` | 7.5% | **35.8%** |
| `r2l` | 0.7% | **9.9%** |
| `normal` *(false flags)* | 2.6% | 6.8% |

Probe detection goes from two-thirds to nearly everything, and U2R roughly
quintuples. The cost is about four extra percentage points of false flags on
normal traffic. For a queue a human is already reviewing, that's a trade worth
making.

### Why R2L and U2R recall look bad

Short version: that's the benchmark doing its job, not the model failing.

**17 of the attack types in `KDDTest+` never appear in `KDDTrain+` at all** —
things like `httptunnel`, `snmpguess`, `xlock`, and `sqlattack` — and most of the
R2L test traffic is made up of exactly those. NSL-KDD was built that way on
purpose, to check whether a model generalizes to attack variants it's never seen
instead of just memorizing the ones it has. That's the whole reason the second
model is in the pipeline.

R2L stays the genuine weak spot. It's close to blind either way, because that's
where almost all 17 of the unseen attack types ended up. I'd rather say that
plainly than bury it.

One more number in the same spirit: about 28% of the `info` tier is attacks that
both models missed. No amount of severity tuning recovers those. That's the
pipeline's false-negative floor.

---

## API

| Endpoint | What it does |
|---|---|
| `GET /flagged-traffic` | Alert feed. Filters: `min_severity`, `category`, `status`, `flagged_only`, `limit`, `offset` |
| `GET /flagged-traffic/{id}` | One alert in full, including raw connection features and triage history |
| `POST /flagged-traffic/{id}/triage` | `{"action": "assign\|resolve\|false_positive\|reopen\|escalate", "analyst": "...", "notes": "..."}` |
| `GET /stats` | Severity, category, and status breakdowns for the dashboard tiles |
| `POST /predict` | Score a single hand-built connection record for what-if checks |
| `GET /model-info` | Everything in `metrics.json`: accuracy, confusion matrix, feature importances |
| `GET /health` | Liveness check |

A few things in here I'd point out:

CORS is an explicit allowlist rather than `*`. The triage endpoints change state
and have no auth on them, so a wildcard would let any page the analyst happens to
have open start driving the alert queue.

`/predict` returns a `warnings` array when it gets a `service`, `flag`, or
`protocol` value that wasn't in the training vocabulary. Those get encoded as all
zeros, which produces a perfectly confident-looking score that you shouldn't
trust, so it says so out loud.

Training now fails loudly on an attack label it doesn't recognize. It used to
quietly bucket them into `dos` with a `.fillna()`, which meant a new label would
corrupt the ground truth that every metric on this page is measured against, and
nothing would have caught it.

---

## What's real and what isn't

NSL-KDD ships as pre-extracted connection records, so it has no timestamps and no
IP addresses. The dashboard's live feed replays the held-out test set through the
model and generates plausible-looking IPs and timestamps so the UI has something
to show.

The classification is completely real. Only the IP and timestamp dressing is
made up. This is flagged in `app.py` too, so it can't get mistaken for the model
inventing its results.

Each event also carries a `true_category_debug` field with the ground truth,
which makes validating things much easier. It's worth stripping before any
blind evaluation.

---

## Where I'd take it next

Real captured traffic is the obvious one. CICIDS2017 flow data from
CICFlowMeter or Zeek has a similar shape to NSL-KDD's 41 features, so swapping it
in would let me test against traffic I generated myself in a home lab instead of
a canned dataset.

After that, an active learning loop: a `/model/retrain` endpoint that feeds
analyst triage decisions back into training, especially the false-positive calls,
since those are the corrections with the most signal in them.

And I'd like to try a small autoencoder in place of the IsolationForest, scoring
anomalies by reconstruction error, mostly to see how a deep learning approach
compares against the classical one already here.
