"""Self-contained synthetic data generation (no external downloads).

Produces three aligned, cross-correlated macro series (GDP growth, inflation,
unemployment) with realistic persistence and an Okun-style growth/unemployment
link, plus FOMC/IMF-style text snippets and matplotlib chart PNGs. A
:class:`SyntheticDataset` bundles all three modalities and can emit a
:class:`~agents.base.ForecastContext` ready for the orchestrator.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless-safe; charts are saved, never shown
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agents.base import ForecastContext  # noqa: E402
from utils import naive_baseline  # noqa: E402

MACRO_COLUMNS = ["gdp_growth", "inflation", "unemployment"]
PRETTY = {
    "gdp_growth": "GDP growth (% q/q ann.)",
    "inflation": "Inflation (% y/y)",
    "unemployment": "Unemployment rate (%)",
}


@dataclass
class SyntheticDataset:
    """Bundle of the three modalities for one forecasting scenario."""

    df: pd.DataFrame
    text_docs: List[str]
    chart_paths: List[str]
    target: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_forecast_context(
        self, target: Optional[str] = None, horizon: int = 1, holdout: int = 0
    ) -> ForecastContext:
        """Build a :class:`ForecastContext`, optionally holding out the last *holdout* rows."""
        tgt = target or self.target
        used = self.df.iloc[:-holdout] if holdout > 0 else self.df
        series = {col: [float(x) for x in used[col].tolist()] for col in MACRO_COLUMNS}
        dates = [str(d) for d in used["date"].tolist()]
        return ForecastContext(
            target=tgt,
            horizon=horizon,
            series=series,
            dates=dates,
            text_docs=list(self.text_docs),
            chart_paths=list(self.chart_paths),
            baseline=naive_baseline(series[tgt], horizon),
            metadata={"source": "synthetic", **self.metadata},
        )


def _quarter_index(n_quarters: int) -> List[str]:
    """Return ``n_quarters`` quarterly labels ending at the current quarter."""
    today = _dt.date.today()
    end = pd.Period(year=today.year, quarter=(today.month - 1) // 3 + 1, freq="Q")
    periods = pd.period_range(end=end, periods=n_quarters, freq="Q")
    return [str(p) for p in periods]


def generate_macro_dataset(n_quarters: int = 80, seed: int = 42) -> pd.DataFrame:
    """Simulate a realistic quarterly macro panel.

    The model couples a business cycle (multi-frequency sinusoids) with AR(1)
    persistence and an Okun-style negative growth/unemployment relationship.
    """
    rng = np.random.default_rng(seed)
    gdp, infl, unemp = [], [], []
    g, pi, u = 2.0, 2.2, 5.0
    for i in range(n_quarters):
        cycle = 1.3 * math.sin(2 * math.pi * i / 24) + 0.5 * math.sin(2 * math.pi * i / 8)
        g = 0.55 * g + 0.45 * (2.0 + cycle) + rng.normal(0, 0.30)
        pi = 0.70 * pi + 0.30 * (2.0 + 0.45 * cycle) + rng.normal(0, 0.20)
        u = 0.85 * u + 0.15 * (5.0 - 0.70 * (g - 2.0)) + rng.normal(0, 0.15)
        gdp.append(round(g, 3))
        infl.append(round(pi, 3))
        unemp.append(round(max(u, 0.5), 3))
    return pd.DataFrame(
        {
            "date": _quarter_index(n_quarters),
            "gdp_growth": gdp,
            "inflation": infl,
            "unemployment": unemp,
        }
    )


def generate_text_snippets(target: str, df: pd.DataFrame, n: int = 5) -> List[str]:
    """Generate FOMC/IMF-style snippets whose tone tracks the recent target trend."""
    series = df[target].tolist()
    recent = series[-4:]
    latest = recent[-1] if recent else 0.0
    direction = "improving" if len(recent) >= 2 and recent[-1] >= recent[0] else "softening"
    rising = direction == "improving"
    label = target.replace("_", " ")

    # For unemployment, "rising" is actually bad news -> flip tone words.
    good = rising if target != "unemployment" else (not rising)
    tone_word = "resilient" if good else "fragile"
    policy = "patient and data-dependent" if good else "prepared to act decisively"

    snippets = [
        f"FOMC minutes: Participants noted that {label} has been {direction}, currently "
        f"near {latest:.1f}. The Committee judged the outlook {tone_word} and characterised "
        f"the appropriate stance of policy as {policy}.",
        f"IMF World Economic Outlook: Activity indicators suggest {label} momentum is "
        f"{direction}. Risks to the projection are "
        f"{'broadly balanced' if good else 'tilted to the downside'}, with financial "
        f"conditions a key swing factor.",
        f"Central bank speech: 'We see a {tone_word} economy. Recent readings on {label} "
        f"reinforce our baseline of a {'soft landing' if good else 'pronounced slowdown'}.'",
        f"Survey of Professional Forecasters: The consensus expects {label} to remain "
        f"{'supported' if good else 'under pressure'} over the coming quarters, citing "
        f"{'easing financial conditions' if good else 'tightening credit and weak orders'}.",
        f"Regional Fed report: Business contacts described demand as "
        f"{'firm' if good else 'subdued'}; the labour market was characterised as "
        f"{'tight' if good else 'cooling'}, consistent with {tone_word} growth.",
    ]
    return snippets[: max(1, min(n, len(snippets)))]


def generate_chart_images(df: pd.DataFrame, target: str, outdir: str) -> List[str]:
    """Render and save chart PNGs; return their paths."""
    os.makedirs(outdir, exist_ok=True)
    paths: List[str] = []
    x = list(range(len(df)))
    ticks = list(range(0, len(df), max(1, len(df) // 8)))
    tick_labels = [df["date"].iloc[i] for i in ticks]

    # 1) Target series with trend.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(x, df[target], color="#1f4e79", linewidth=2, label=PRETTY.get(target, target))
    ax.axhline(float(df[target].mean()), color="#999", linestyle="--", linewidth=1, label="mean")
    ax.set_title(f"{PRETTY.get(target, target)} — synthetic history")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    target_path = os.path.join(outdir, f"{target}_history.png")
    fig.savefig(target_path, dpi=110)
    plt.close(fig)
    paths.append(target_path)

    # 2) Macro overview (all three, standardised for comparability).
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for col, color in zip(MACRO_COLUMNS, ["#1f4e79", "#c0504d", "#4f8f3f"]):
        z = (df[col] - df[col].mean()) / (df[col].std() + 1e-9)
        ax.plot(x, z, linewidth=1.6, color=color, label=PRETTY.get(col, col))
    ax.set_title("Macro overview (standardised)")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    overview_path = os.path.join(outdir, "macro_overview.png")
    fig.savefig(overview_path, dpi=110)
    plt.close(fig)
    paths.append(overview_path)
    return paths


def generate_all(
    target: str = "gdp_growth",
    n_quarters: int = 80,
    seed: int = 42,
    charts_dir: str = "generated_charts",
    n_text: int = 5,
) -> SyntheticDataset:
    """One-call generation of all three modalities."""
    df = generate_macro_dataset(n_quarters=n_quarters, seed=seed)
    text_docs = generate_text_snippets(target, df, n=n_text)
    chart_paths = generate_chart_images(df, target, charts_dir)
    return SyntheticDataset(
        df=df,
        text_docs=text_docs,
        chart_paths=chart_paths,
        target=target,
        metadata={"n_quarters": n_quarters, "seed": seed},
    )
