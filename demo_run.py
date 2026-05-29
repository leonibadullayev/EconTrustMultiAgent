#!/usr/bin/env python3
"""EconTrustMultiAgent — enhanced end-to-end demo.

Runs the full pipeline against self-contained synthetic data and produces:

1. A headline trust-weighted forecast (printed) with per-agent contributions.
2. The audit trace pulled back out of the database.
3. An **interactive HTML decision DAG** (Pyvis) — ``outputs/audit_dag.html``.
4. A **trust-evolution plot** from a real rolling-origin simulation —
   ``outputs/trust_evolution.png``.
5. A **privacy-utility Pareto frontier** (RMSFE increase vs epsilon) —
   ``outputs/privacy_pareto.png``.

Everything runs on CPU in seconds using deterministic fallbacks. Set
``ECONTRUST_ENABLE_HF=1`` to use the real DistilBERT/CLIP/FinBERT/sentence
encoders and ``ECONTRUST_ENABLE_LLM=1`` for the phi-2 residual correction.
"""

from __future__ import annotations

import argparse
import json
import os
import webbrowser
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agents import build_enabled_agents  # noqa: E402
from audit import AuditLogger  # noqa: E402
from config_loader import get_config  # noqa: E402
from coordination import Orchestrator  # noqa: E402
from coordination.trust_voting import TrustWeightedVoting  # noqa: E402
from data import generate_all  # noqa: E402
from privacy.dp_utils import compute_privacy_utility_frontier, opacus_available, torch_available  # noqa: E402
from utils import set_global_seed  # noqa: E402

# Colour scheme for the DAG nodes.
_AGENT_COLORS = {
    "context": "#37474f",
    "retrieval": "#1f77b4",
    "multimodal": "#9467bd",
    "forecasting": "#2ca02c",
    "sentiment": "#ff7f0e",
    "audit": "#7f7f7f",
    "__aggregate__": "#d62728",
}


# --------------------------------------------------------------------------- #
# Visualisation 1: interactive audit DAG (Pyvis, optional)
# --------------------------------------------------------------------------- #
def create_audit_html(audit_trace: List[Dict[str, Any]], job_id: str, output_path: str) -> Optional[str]:
    """Render an interactive decision-lineage DAG to *output_path*.

    Nodes: a context source, one per agent, and the final aggregate. Edges carry
    the flow of evidence; hovering a node reveals its prediction/confidence and a
    JSON snippet of its evidence. Pyvis is optional — if missing, a warning is
    printed and the function returns ``None`` without failing the demo.
    """
    try:
        from pyvis.network import Network
    except Exception:
        print("  [warn] pyvis not installed; skipping interactive DAG "
              "(install with `pip install pyvis`).")
        return None

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # cdn_resources="in_line" inlines vis-network JS/CSS so the produced HTML is a
    # single self-contained file (no ./lib folder, works offline, portable).
    try:
        net = Network(height="640px", width="100%", directed=True, bgcolor="#ffffff",
                      font_color="#222", cdn_resources="in_line")
    except TypeError:  # very old pyvis without cdn_resources
        net = Network(height="640px", width="100%", directed=True, bgcolor="#ffffff", font_color="#222")
    net.barnes_hut(gravity=-8000, spring_length=180)

    net.add_node(
        "context", label="Input Context", color=_AGENT_COLORS["context"], shape="box", size=28,
        title=f"Job {job_id}\nMultimodal input: time-series + text + chart",
    )

    agent_records = [r for r in audit_trace if r["agent_name"] != "__aggregate__"]
    aggregate = next((r for r in audit_trace if r["agent_name"] == "__aggregate__"), None)

    for rec in agent_records:
        name = rec["agent_name"]
        pred = rec.get("prediction")
        pred_str = "—" if pred is None else f"{pred:.3f}"
        evidence_json = json.dumps(rec.get("evidence", {}), indent=2)[:900]
        title = (
            f"{name}\nprediction: {pred_str}\nconfidence: {rec.get('confidence', 0):.3f}\n"
            f"latency: {rec.get('latency_ms', 0):.1f} ms\n\nevidence:\n{evidence_json}"
        )
        net.add_node(
            name, label=f"{name}\n{pred_str}", color=_AGENT_COLORS.get(name, "#1f77b4"),
            shape="ellipse", size=24, title=title,
        )
        net.add_edge("context", name, color="#bbbbbb")

    if aggregate is not None:
        final = aggregate.get("prediction")
        final_str = "—" if final is None else f"{final:.3f}"
        agg_evidence = json.dumps(aggregate.get("evidence", {}), indent=2)[:1200]
        net.add_node(
            "__aggregate__", label=f"Trust-Weighted\nForecast: {final_str}",
            color=_AGENT_COLORS["__aggregate__"], shape="box", size=32,
            title=f"meta-confidence: {aggregate.get('confidence', 0):.3f}\n\n{agg_evidence}",
        )
        weights = aggregate.get("evidence", {}).get("weights", {})
        for rec in agent_records:
            name = rec["agent_name"]
            if rec.get("prediction") is None:
                net.add_edge(name, "__aggregate__", color="#dddddd", dashes=True, title="passive (no vote)")
            else:
                w = weights.get(name, 0)
                net.add_edge(name, "__aggregate__", value=float(w) * 10 + 1,
                             color="#888888", title=f"weight={w}")

    try:
        net.write_html(output_path, notebook=False, open_browser=False)
    except TypeError:  # older pyvis signatures
        try:
            net.write_html(output_path)
        except Exception:
            net.save_graph(output_path)
    return output_path


# --------------------------------------------------------------------------- #
# Visualisation 2: trust evolution (real rolling-origin simulation)
# --------------------------------------------------------------------------- #
def simulate_trust_evolution(cfg, dataset, target: str, horizon: int, windows: int = 12):
    """Run a rolling-origin backtest, updating trust against realised values.

    Returns the trust history (one snapshot per step) and the final trust dict.
    Uses a dedicated orchestrator with no audit logger so the demo DB stays clean.
    """
    voting = TrustWeightedVoting(cfg.section("trust"))
    agents = build_enabled_agents(cfg.section("agents"))
    voting.register_many([a.name for a in agents])
    voting.snapshot()  # step 0: initial trust
    orchestrator = Orchestrator(cfg, audit_logger=None, agents=agents, voting=voting)

    n = len(dataset.df)
    start = max(24, n - windows - horizon)
    for end in range(start, n - horizon + 1):
        context = dataset.to_forecast_context(target=target, horizon=horizon, holdout=n - end)
        actual = float(dataset.df[target].iloc[end + horizon - 1])
        orchestrator.forecast_sync(context, job_id=f"sim-{end}", actual=actual)
    return voting.history, voting.get_trust()


def plot_trust_evolution(history: List[Dict[str, Any]], output_path: str) -> str:
    """Plot per-agent trust scores over the rolling-origin update steps."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    steps = [h["step"] for h in history]
    names = sorted({n for h in history for n in h["trust"]})

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name in names:
        series = [h["trust"].get(name, float("nan")) for h in history]
        ax.plot(steps, series, marker="o", markersize=3, linewidth=1.8,
                label=name, color=_AGENT_COLORS.get(name))
    ax.axhline(0.5, color="#999", linestyle="--", linewidth=1, label="initial (0.5)")
    ax.set_title("Trust evolution (rolling-origin backtest)")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Trust score")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


# --------------------------------------------------------------------------- #
# Visualisation 3: privacy-utility Pareto frontier
# --------------------------------------------------------------------------- #
def plot_privacy_pareto(frontier: List[Dict[str, float]], output_path: str, real: bool) -> str:
    """Plot RMSFE increase (%) vs privacy budget epsilon (lower eps = more private)."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    finite = [p for p in frontier if p["epsilon"] != float("inf")]
    eps = [p["epsilon"] for p in finite]
    inc = [p["rmsfe_increase_pct"] for p in finite]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(eps, inc, marker="o", color="#1f4e79", linewidth=2)
    for p in finite:
        ax.annotate(f"ε={p['epsilon']:g}", (p["epsilon"], p["rmsfe_increase_pct"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xscale("log")
    ax.set_title(f"Privacy–utility Pareto frontier ({'real DP-SGD' if real else 'mock'})")
    ax.set_xlabel("Privacy budget ε (log scale; smaller = more private)")
    ax.set_ylabel("RMSFE increase vs non-private (%)")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


# --------------------------------------------------------------------------- #
# Orchestration of the demo
# --------------------------------------------------------------------------- #
def _print_header(text: str) -> None:
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


def main() -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="EconTrustMultiAgent demo")
    parser.add_argument("--target", default=cfg.get("forecast.target", "gdp_growth"),
                        choices=["gdp_growth", "inflation", "unemployment"])
    parser.add_argument("--horizon", type=int, default=int(cfg.get("forecast.horizon", 1)))
    parser.add_argument("--outdir", default=cfg.get("paths.outputs", "outputs"))
    parser.add_argument("--open-browser", action="store_true",
                        help="Attempt to open the audit DAG in a browser.")
    args = parser.parse_args()

    set_global_seed(int(cfg.get("project.seed", 42)))
    os.makedirs(args.outdir, exist_ok=True)

    _print_header(f"EconTrustMultiAgent demo — target='{args.target}', horizon={args.horizon}")
    print(f"  HuggingFace models: {'ENABLED' if os.environ.get('ECONTRUST_ENABLE_HF') else 'fallback (deterministic)'}")
    print(f"  Fusion backend    : {'torch' if torch_available() else 'numpy'}")

    # 1) Synthetic data ------------------------------------------------------
    _print_header("[1/6] Generating synthetic multimodal data")
    dataset = generate_all(
        target=args.target,
        n_quarters=int(cfg.get("forecast.history_quarters", 80)),
        seed=int(cfg.get("project.seed", 42)),
        charts_dir=cfg.get("paths.generated_charts", "generated_charts"),
    )
    print(f"  Macro panel : {len(dataset.df)} quarters, columns={list(dataset.df.columns)}")
    print(f"  Text docs   : {len(dataset.text_docs)} central-bank/IMF snippets")
    print(f"  Charts      : {dataset.chart_paths}")

    # 2) Headline forecast (audited) ----------------------------------------
    _print_header("[2/6] Running trust-weighted multi-agent forecast")
    audit = AuditLogger()
    job_id = "demo"
    audit.create_job(job_id, target=args.target, horizon=args.horizon)
    orchestrator = Orchestrator(cfg, audit_logger=audit)
    context = dataset.to_forecast_context(target=args.target, horizon=args.horizon)
    result = orchestrator.forecast_sync(context, job_id=job_id)
    audit.update_job(job_id, status="COMPLETED", result=result.to_dict())

    print(f"  Shared baseline anchor : {result.baseline:.4f}")
    print(f"  FINAL FORECAST         : {result.final_prediction:.4f}")
    print(f"  Meta-confidence        : {result.meta_confidence:.3f} "
          f"(agreement={result.agreement:.3f}, voters={result.num_voters})")
    print("  Per-agent contributions:")
    for c in result.contributions:
        print(f"    - {c['agent']:<12} pred={c['prediction']:>8.4f}  "
              f"trust={c['trust']:.3f}  weight={c['weight']:.3f}")
    passive = [o["agent_name"] for o in result.agent_outputs if o["prediction"] is None]
    if passive:
        print(f"  Passive (non-voting)   : {', '.join(passive)}")

    # 3) Audit trace ---------------------------------------------------------
    _print_header("[3/6] Retrieving audit trace from the database")
    trace = audit.get_trace(job_id)
    print(f"  {len(trace)} provenance records logged for job '{job_id}':")
    for rec in trace:
        pred = rec["prediction"]
        pred_s = "—" if pred is None else f"{pred:.4f}"
        print(f"    [{rec['id']:>3}] {rec['agent_name']:<13} pred={pred_s:>9}  "
              f"conf={rec['confidence']:.3f}  ({rec['latency_ms']:.1f} ms)")

    # 4) Interactive DAG -----------------------------------------------------
    _print_header("[4/6] Building interactive audit DAG (Pyvis)")
    dag_path = create_audit_html(trace, job_id, os.path.join(args.outdir, "audit_dag.html"))
    if dag_path:
        print(f"  Wrote interactive decision DAG -> {dag_path}")
        if args.open_browser or os.environ.get("ECONTRUST_OPEN_BROWSER"):
            try:
                webbrowser.open(f"file://{os.path.abspath(dag_path)}")
            except Exception:
                pass

    # 5) Trust evolution -----------------------------------------------------
    _print_header("[5/6] Simulating trust evolution (rolling-origin backtest)")
    history, final_trust = simulate_trust_evolution(cfg, dataset, args.target, args.horizon)
    trust_path = plot_trust_evolution(history, os.path.join(args.outdir, "trust_evolution.png"))
    print(f"  Ran {len(history) - 1} online update steps.")
    print("  Final adapted trust scores:")
    for name, score in sorted(final_trust.items(), key=lambda kv: -kv[1]):
        bar = "#" * int(round(score * 30))
        print(f"    {name:<13} {score:.3f}  {bar}")
    print(f"  Wrote trust-evolution plot -> {trust_path}")

    # 6) Privacy-utility frontier -------------------------------------------
    _print_header("[6/6] Privacy–utility trade-off")
    fed_on = bool(cfg.get("privacy.federated.enabled"))
    dp_on = bool(cfg.get("privacy.differential_privacy.enabled"))
    use_real = fed_on and dp_on and torch_available() and opacus_available()
    dp_cfg = cfg.section("privacy.differential_privacy")
    frontier = compute_privacy_utility_frontier(dp_cfg, real=use_real)
    pareto_path = plot_privacy_pareto(frontier, os.path.join(args.outdir, "privacy_pareto.png"), use_real)
    print(f"  Federated enabled={fed_on}, DP enabled={dp_on} -> "
          f"{'REAL DP-SGD frontier' if use_real else 'mock frontier (illustrative)'}")
    print("  RMSFE increase vs privacy budget:")
    for p in frontier:
        eps = "∞" if p["epsilon"] == float("inf") else f"{p['epsilon']:g}"
        print(f"    ε={eps:>4}  RMSFE={p['rmsfe']:.4f}  (+{p['rmsfe_increase_pct']:.1f}%)")
    print(f"  Wrote privacy Pareto plot -> {pareto_path}")

    _print_header("Demo complete")
    print("  Artifacts:")
    print(f"    - {os.path.join(args.outdir, 'audit_dag.html')}  (open in a browser)")
    print(f"    - {os.path.join(args.outdir, 'trust_evolution.png')}")
    print(f"    - {os.path.join(args.outdir, 'privacy_pareto.png')}")
    print(f"    - {dataset.chart_paths[0]} (and macro_overview.png)")
    print()


if __name__ == "__main__":
    main()
