# EconTrustMultiAgent

**A production-grade, reusable multi-agent system for _trustworthy_ economic forecasting.**

EconTrustMultiAgent combines multimodal grounding (time-series + central-bank
text + chart images), **trust-weighted multi-agent coordination** with
end-to-end provenance logging, **privacy-aware learning** (federated + differential
privacy), and **explainable agent chains** (interactive audit DAGs, lineage
tracking, trust-evolution and privacy–utility visualisations).

It runs out-of-the-box with `docker-compose up --build`, and the bundled demo
(`python demo_run.py`) produces an interactive HTML decision graph, a trust-evolution
plot, and a privacy–utility Pareto frontier — all on CPU, in seconds.

---

## Research contributions (C1–C4) → where they live

| # | Contribution | Implementation |
|---|--------------|----------------|
| **C1** | Multimodal grounding | `agents/multimodal_agent.py` (DistilBERT + time-series patch embedding + CLIP), `fusion/` (cross-attention & late fusion), `agents/retrieval_agent.py` (GraphRAG) |
| **C2** | Multi-agent coordination & auditability | `coordination/trust_voting.py`, `coordination/orchestrator.py`, `audit/` (SQLAlchemy provenance), interactive DAG in `demo_run.py` |
| **C3** | Privacy–utility trade-offs | `privacy/federated_client.py` (Flower FedAvg/FedProx), `privacy/dp_utils.py` (Opacus DP-SGD + Pareto frontier) |
| **C4** | Explainability for agent chains | per-agent `evidence`, audit DAG, lineage records, feature/signal attribution in each agent's evidence |

---

## Architecture

```
                         ┌──────────────────────────────────────────┐
   POST /forecast  ─────▶│  FastAPI (api/main.py)                    │
   GET  /job/{id}/status │   • enqueues Celery task (or inline BG)   │
   GET  /audit/trace/{id}│   • reads audit DB                        │
   GET  /health          └───────────────┬──────────────────────────┘
                                          │ (Redis broker)
                                          ▼
                          ┌───────────────────────────────┐
                          │ Celery worker (tasks/worker.py)│
                          │   execute_forecast_job()       │
                          └───────────────┬───────────────┘
                                          ▼
        ┌─────────────────────────  Orchestrator  ─────────────────────────┐
        │              (coordination/orchestrator.py, asyncio.gather)        │
        │                                                                    │
        │   RetrievalAgent  MultimodalAgent  ForecastingAgent  SentimentAgent│
        │      (GraphRAG)     (text+ts+img)     (BVAR+LLM)       (FinBERT)    │
        │          │              │  fusion/       │                 │       │
        │          └──────────────┴────────┬───────┴─────────────────┘       │
        │                                   ▼                                 │
        │                TrustWeightedVoting (trust_voting.py)                │
        │            trust-weighted average + meta-confidence                 │
        └───────────────────────────────────┬────────────────────────────────┘
                                             ▼
                       AuditLogger ──▶ PostgreSQL / SQLite  (audit/)
                                             │
                                             ▼
                  demo_run.py: audit_dag.html · trust_evolution.png · privacy_pareto.png
```

---

## Project structure

```
EconTrustMultiAgent/
├── api/                 # FastAPI app + Pydantic schemas
│   ├── main.py          #   /forecast /job/{id}/status /audit/trace/{id} /health
│   └── models.py
├── agents/              # Pluggable agents (subclass BaseAgent)
│   ├── base.py          #   AgentOutput, ForecastContext, BaseAgent (+ safe_run)
│   ├── retrieval_agent.py
│   ├── multimodal_agent.py
│   ├── forecasting_agent.py
│   ├── sentiment_agent.py     # NEW — extensibility demo (FinBERT)
│   └── audit_agent.py
├── coordination/
│   ├── orchestrator.py  # runs agents concurrently, aggregates, logs
│   └── trust_voting.py  # trust-weighted voting + online trust updates
├── fusion/
│   ├── cross_attention.py     # nn.MultiheadAttention (torch) / numpy fallback
│   ├── late_fusion.py
│   └── factory.py             # build_fusion(config)
├── privacy/
│   ├── federated_client.py    # Flower EconClient (FedAvg/FedProx) + simulation
│   └── dp_utils.py            # Opacus DP-SGD + privacy–utility frontier
├── audit/
│   ├── models.py        # AuditRecord, ForecastJob (SQLAlchemy)
│   └── logger.py        # AuditLogger
├── data/
│   └── synthetic_generator.py # macro series + text + chart PNGs (self-contained)
├── tasks/
│   └── worker.py        # Celery app + execute_forecast_job()
├── tests/               # pytest + pytest-asyncio
│   ├── test_api.py
│   └── test_agents.py
├── config.yaml          # ALL parameters (agents, trust, privacy, target, ...)
├── config_loader.py     # env-substituting config loader
├── utils.py             # seeding, baselines, capability flags
├── demo_run.py          # enhanced demo with all visualisations
├── Dockerfile · docker-compose.yml · requirements.txt · .env.example
```

---

## Quickstart

### Option A — Full stack with Docker (API + worker + Redis + Postgres)

```bash
cp .env.example .env          # optional; sensible defaults are baked in
docker-compose up --build
```

Then:

```bash
# Submit an async forecast
curl -s -X POST http://localhost:8000/forecast \
     -H "Content-Type: application/json" \
     -d '{"target": "gdp_growth", "horizon": 1}'
# -> {"job_id":"...","status":"PENDING","mode":"celery", ...}

curl -s http://localhost:8000/job/<job_id>/status      # poll result
curl -s http://localhost:8000/audit/trace/<job_id>     # full provenance
open http://localhost:8000/docs                        # interactive API docs
```

### Option B — Local demo (no Docker), CPU, seconds

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or the lightweight core (see note below)
python demo_run.py                        # uses target from config.yaml
python demo_run.py --target inflation --open-browser
```

> **Lightweight core:** the demo and the full test-suite run without the heavy ML
> stack. The minimum needed is:
> `numpy pandas scipy matplotlib statsmodels pydantic sqlalchemy fastapi httpx pytest pytest-asyncio pyvis networkx python-dotenv pyyaml`.
> Without torch/transformers, agents transparently use fast deterministic
> fallbacks (see *Graceful degradation* below).

---

## The demo and its outputs

`python demo_run.py` runs all six stages and writes three artifacts to `outputs/`:

1. **`outputs/audit_dag.html`** — an **interactive Pyvis decision graph**. An
   `Input Context` node fans out to one node per agent (colour-coded:
   retrieval=blue, multimodal=purple, forecasting=green, sentiment=orange,
   audit=grey), which converge on a red `Trust-Weighted Forecast` node. Edge
   thickness encodes each agent's voting weight; the passive audit agent is a
   dashed (non-voting) edge. **Hovering any node** reveals its prediction,
   confidence, latency and a JSON snippet of its evidence — the full decision
   lineage, zoomable and draggable in a browser.
2. **`outputs/trust_evolution.png`** — per-agent trust over a **real
   rolling-origin backtest**. Voting agents diverge from the 0.5 prior as they
   are rewarded/penalised against realised values; the passive audit agent
   stays flat at 0.5.
3. **`outputs/privacy_pareto.png`** — the **privacy–utility Pareto frontier**:
   RMSFE increase (%) vs privacy budget ε (log scale). Tighter privacy (small ε)
   costs accuracy along a smooth convex curve.

Plus `generated_charts/{target}_history.png` and `macro_overview.png`.

The terminal prints the headline forecast, per-agent contributions
(prediction · trust · weight), the audit trace, the adapted trust scores, and
the privacy–utility table. See the bottom of this README for a sample run.

---

## Configuration (`config.yaml`)

Everything is configurable; environment variables (`${VAR:-default}`) are
substituted at load time. Highlights:

```yaml
forecast:        { target: gdp_growth, horizon: 1, history_quarters: 80 }
agents:
  retrieval:   { enabled: true, top_k: 4 }
  multimodal:  { enabled: true, fusion: cross_attention, embed_dim: 128 }
  forecasting: { enabled: true, lags: 2, use_llm_residual: true }
  sentiment:   { enabled: true, delta_scale: 0.5 }      # the NEW agent
  audit:       { enabled: true }
fusion:  { type: cross_attention, embed_dim: 128, num_heads: 4 }
trust:   { initial: 0.5, learning_rate: 0.25, decay: 0.05 }
privacy:
  federated:            { enabled: false, num_clients: 5, rounds: 3, strategy: fedavg }
  differential_privacy: { enabled: false, epsilon: 3.0, delta: 1.0e-5 }
```

---

## Agents

All agents subclass `BaseAgent` and return a uniform `AgentOutput`
(`prediction`, `confidence`, `evidence`). The orchestrator always calls
`safe_run`, which times the agent and converts any exception into a well-formed
failed output — **one agent crashing never breaks the ensemble**.

| Agent | Role | Real model (optional) | Fallback |
|-------|------|-----------------------|----------|
| `RetrievalAgent` | GraphRAG over a synthetic economic knowledge graph | sentence-transformers (MiniLM) | deterministic hashed-BoW cosine |
| `MultimodalAgent` | Fuse text + time-series + chart via `fusion/` | DistilBERT + CLIP | hashed text, patch stats, pixel stats |
| `ForecastingAgent` | Bayesian-VAR (ridge/Minnesota prior) + residual correction | phi-2 LLM residual | recent-bias statistical residual |
| `SentimentAgent` **(new)** | Text tone → forecast delta | FinBERT (`ProsusAI/finbert`) | finance lexicon |
| `AuditAgent` | Passive provenance observer (no vote) | — | — |

### Extensibility — adding an agent (how `SentimentAgent` was added)

```python
from agents.base import AgentOutput, BaseAgent, ForecastContext

class MyAgent(BaseAgent):
    name = "my_agent"
    async def run(self, context: ForecastContext) -> AgentOutput:
        delta = ...  # your signal
        return AgentOutput(self.name, prediction=context.baseline + delta,
                           confidence=0.7, evidence={"why": "..."})
```

Register it in `agents/__init__.py` (`_AGENT_CLASSES`) and add a block under
`agents:` in `config.yaml`. It is now a first-class, **trust-weighted, audited**
voter — no orchestrator changes required.

---

## Trust coordination

`TrustWeightedVoting` keeps a trust score per agent (init **0.5**):

- **Aggregate:** weight = `trust × confidence`; final = trust-weighted average of
  numeric predictions. **Meta-confidence** blends inter-agent *agreement*
  (low spread) with weighted confidence.
- **Online update:** reward = `exp(-|error| / reward_scale) ∈ (0,1]`; trust moves
  toward reward with a **decaying learning rate** `lr_t = lr / (1 + decay·step)`.
  Every step is recorded in `history` for the trust-evolution plot.

---

## Privacy (C3)

- **Federated learning** (`privacy/federated_client.py`): `EconClient` is a
  Flower `NumPyClient` doing local SGD; **FedProx** adds the proximal term,
  **FedAvg** is the default. `run_federated_simulation(config)` wires up N clients
  over R rounds (returns a `status: skipped` dict if Flower/torch are absent).
- **Differential privacy** (`privacy/dp_utils.py`): `apply_differential_privacy`
  wraps a model/optimizer/loader with **Opacus DP-SGD** (target-ε API), applied
  *locally per client* in federated mode.
- **Privacy–utility frontier**: `compute_privacy_utility_frontier(config, real=...)`.
  Returns a realistic mock frontier instantly (`real=False`, the default for the
  demo) or runs actual DP-SGD at each ε when `real=True` and deps are present.

Enable both in `config.yaml` (`privacy.federated.enabled`,
`privacy.differential_privacy.enabled`); the demo then uses the real DP frontier
if torch + opacus are installed.

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/forecast` | Submit async job → `{job_id, status, mode}` (202). Body: `{target?, horizon?, history_quarters?, seed?}` |
| `GET`  | `/job/{id}/status` | Job lifecycle + final result |
| `GET`  | `/audit/trace/{id}` | Full provenance (one record per agent + aggregate) |
| `GET`  | `/health` | Status, enabled agents, DB connectivity, fusion backend |

If a Celery broker is unreachable, `/forecast` automatically falls back to an
in-process background task (`mode: "inline"`), so the API is always usable.

---

## Enabling the real models

```bash
export ECONTRUST_ENABLE_HF=1     # DistilBERT, CLIP, FinBERT, MiniLM
export ECONTRUST_ENABLE_LLM=1    # microsoft/phi-2 residual correction
python demo_run.py
```

(Off by default so the demo never blocks on multi-hundred-MB downloads and runs
identically on any CPU box. Behaviour/structure are unchanged — only the
encoders are swapped in.)

---

## Testing

```bash
pytest                      # 13 tests: agents (incl. SentimentAgent), trust, API
```

Covers each agent's contract, both fusion strategies, sentiment sign sensitivity,
fault isolation, trust aggregation/update, and the API endpoints (health,
submit, status, trace) end-to-end against a temp SQLite DB.

---

## Graceful degradation (design note)

Production robustness is a first-class goal:

- **No heavy deps?** torch/transformers/opacus/flwr are imported lazily and
  guarded; agents and fusion fall back to deterministic NumPy implementations.
- **No Pyvis?** the DAG step prints a warning and is skipped; the demo still
  finishes.
- **No broker?** the API runs jobs inline.
- **Agent throws?** `safe_run` logs it and returns a failed output; the ensemble
  continues.
- **Too little data for BVAR?** the forecasting agent falls back to
  random-walk-with-drift.

Everything is type-hinted and docstring'd.

---

## Sample terminal output

```
[2/6] Running trust-weighted multi-agent forecast
  Shared baseline anchor : 2.8459
  FINAL FORECAST         : 2.7584
  Meta-confidence        : 0.744 (agreement=0.780, voters=4)
  Per-agent contributions:
    - retrieval    pred=  2.8734  trust=0.500  weight=0.229
    - multimodal   pred=  3.1568  trust=0.500  weight=0.240
    - forecasting  pred=  2.3754  trust=0.500  weight=0.289
    - sentiment    pred=  2.7125  trust=0.500  weight=0.242
  Passive (non-voting)   : audit
...
[6/6] Privacy–utility trade-off
    ε= 1   RMSFE=0.5625  (+25.0%)
    ε= 8   RMSFE=0.4641  (+3.1%)
    ε= ∞   RMSFE=0.4500  (+0.0%)
```

---

## License

Released under the MIT License — see `LICENSE`.
