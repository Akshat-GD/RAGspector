"""Figures for the report (Matplotlib).

Design rules followed in every figure:

* colour follows the ENTITY (a policy keeps its colour in every figure), in a
  fixed, colour-blind-validated order -- never cycled;
* one axis per chart (no dual axes);
* 2 px lines, recessive hairline grid, direct labels at the line ends in
  addition to a legend, and text always in ink colours, never the series colour;
* status (High / Medium / Low) is carried by a text label, never colour alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
#: Fixed policy -> colour assignment (validated categorical slots 1-4).
POLICY_COLOURS = {"adaptive": "#2a78d6", "fixed": "#eb6834", "random": "#1baf7a", "uniform": "#eda100"}
POLICY_ORDER = ("adaptive", "fixed", "random", "uniform")
BAR = "#2a78d6"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)


def _figure(width: float = 7.5, height: float = 4.4):
    # The backend is left to the environment (inline in notebooks; set
    # MPLBACKEND=Agg for headless scripts and tests).
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def _save(fig, path: Optional[str | Path]):
    fig.tight_layout()
    if path:
        import matplotlib.pyplot as plt

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, facecolor=fig.get_facecolor())
        # A saved figure is shown from its PNG; closing it stops notebooks from
        # rendering every chart twice and keeps many figures from piling up.
        plt.close(fig)
    return fig


def _spread_labels(endpoints: list[tuple[str, float]], minimum_gap: float) -> dict[str, float]:
    """Nudge end-of-line labels apart so they never overlap."""
    placed: dict[str, float] = {}
    previous = None
    for name, value in sorted(endpoints, key=lambda item: item[1]):
        position = value if previous is None else max(value, previous + minimum_gap)
        placed[name] = position
        previous = position
    return placed


def plot_discovery_curves(curves: dict[str, dict[str, list[float]]], budget: int, f_pool: Optional[int] = None,
                          path: Optional[str | Path] = None):
    """Fault-discovery curve F_t: mean over seeds with a 10-90% band."""
    fig, ax = _figure()
    ends = []
    for policy in POLICY_ORDER:
        if policy not in curves or not curves[policy].get("mean"):
            continue
        data = curves[policy]
        x = list(range(1, len(data["mean"]) + 1))
        colour = POLICY_COLOURS[policy]
        ax.fill_between(x, data["low"], data["high"], color=colour, alpha=0.10, linewidth=0)
        ax.plot(x, data["mean"], color=colour, linewidth=2, solid_capstyle="round", label=policy)
        ax.plot(x[-1], data["mean"][-1], "o", color=colour, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2)
        ends.append((policy, data["mean"][-1]))
    top = max((v for _, v in ends), default=1.0) or 1.0
    for policy, y in _spread_labels(ends, 0.055 * top).items():
        value = dict(ends)[policy]
        ax.annotate(f"{policy}  {value:.1f}", (budget, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    subtitle = f" (pool holds {f_pool} signatures)" if f_pool else ""
    _style(ax, f"Fault discovery at a budget of {budget} valid tests{subtitle}",
           "Valid tests executed", "Distinct certified failure signatures F_t")
    ax.set_xlim(1, max(budget, 2) * 1.22)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK_2)
    return _save(fig, path)


def plot_auc_by_budget(summary: Sequence[dict[str, Any]], path: Optional[str | Path] = None,
                       metric: str = "auc", ylabel: str = "Mean AUC of the discovery curve"):
    """One line per policy across budgets (mean over seeds, +/- 1 SD band)."""
    fig, ax = _figure()
    ends = []
    for policy in POLICY_ORDER:
        rows = sorted((r for r in summary if r["policy"] == policy), key=lambda r: r["budget"])
        if not rows:
            continue
        x = [r["budget"] for r in rows]
        y = [r[f"{metric}_mean"] or 0.0 for r in rows]
        sd = [r[f"{metric}_sd"] or 0.0 for r in rows]
        colour = POLICY_COLOURS[policy]
        ax.fill_between(x, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)], color=colour, alpha=0.10,
                        linewidth=0)
        ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=2, label=policy)
        ends.append((policy, y[-1], x[-1]))
    if ends:
        top = max(v for _, v, _ in ends) or 1.0
        placed = _spread_labels([(p, v) for p, v, _ in ends], 0.055 * top)
        for policy, value, x_end in ends:
            ax.annotate(f"{policy}  {value:.2f}", (x_end, placed[policy]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_xlim(right=max(x for _, _, x in ends) * 1.2)
        ax.set_xticks(sorted({r["budget"] for r in summary}))
    _style(ax, f"{ylabel} by budget", "Budget (valid tests)", ylabel)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK_2)
    return _save(fig, path)


def plot_reliability_profile(profile: dict[str, dict[str, Any]], path: Optional[str | Path] = None,
                             title: str = "Reliability profile"):
    """Posterior-mean robustness per dimension with its 95% credible interval."""
    fig, ax = _figure(7.5, 3.9)
    dimensions = list(profile.keys())[::-1]  # first dimension at the top
    for i, dimension in enumerate(dimensions):
        row = profile[dimension]
        ax.barh(i, row["robustness"], height=0.42, color=BAR)
        ax.plot([row["ci_lower"], row["ci_upper"]], [i, i], color=INK, linewidth=1.5, solid_capstyle="butt")
        for edge in (row["ci_lower"], row["ci_upper"]):
            ax.plot([edge, edge], [i - 0.13, i + 0.13], color=INK, linewidth=1.5)
        ax.text(1.03, i, f"{row['robustness']:.2f}  {row['label']}  (n = {row['valid_tests']})", va="center",
                fontsize=9, color=INK)
    ax.set_yticks(range(len(dimensions)))
    ax.set_yticklabels([d.capitalize() for d in dimensions])
    _style(ax, title, "Robustness R̂ (bar) with 95% credible interval (bracket)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_xlim(0, 1.55)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    return _save(fig, path)


def plot_h1(decisions: Sequence[dict[str, Any]], path: Optional[str | Path] = None):
    """Per-seed AUC difference (adaptive minus baseline) with bootstrap intervals."""
    fig, ax = _figure(7.5, 4.2)
    baselines = [b for b in ("fixed", "random", "uniform")
                 if any(c["baseline"] == b for d in decisions for c in d["comparisons"])]
    offsets = {b: (i - (len(baselines) - 1) / 2) * 0.22 for i, b in enumerate(baselines)}
    budgets = [d["budget"] for d in decisions]
    for baseline in baselines:
        colour = POLICY_COLOURS[baseline]
        for position, decision in enumerate(decisions):
            comparison = next((c for c in decision["comparisons"] if c["baseline"] == baseline), None)
            if comparison is None:
                continue
            x = position + offsets[baseline]
            ax.plot([x, x], [comparison["ci_low"], comparison["ci_high"]], color=colour, linewidth=2)
            ax.plot(x, comparison["mean_difference"], "o", color=colour, markersize=8, markeredgecolor=SURFACE,
                    markeredgewidth=2, label=f"adaptive − {baseline}" if position == 0 else None)
    ax.axhline(0, color=INK_2, linewidth=1)
    for position, decision in enumerate(decisions):
        ax.annotate(f"H1 {decision['decision']}", (position, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, -6), textcoords="offset points", ha="center", va="top", fontsize=9, color=INK)
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([f"{b:g}" for b in budgets])
    _style(ax, "AUC difference with 95% bootstrap intervals over seeds", "Budget (valid tests)",
           "AUC(adaptive) − AUC(baseline)")
    # Head-room for the H1 labels, and the legend below the axis so that neither
    # ever sits on top of a data point.
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.14 * (high - low))
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), labelcolor=INK_2,
              ncol=len(baselines))
    return _save(fig, path)


def plot_baseline_retrieval(reciprocal_ranks: Sequence[float], labels: Sequence[str],
                            path: Optional[str | Path] = None):
    """Reciprocal rank of the gold chunk per benchmark case (cf. report Figure 5.1)."""
    width = max(7.5, 0.28 * len(labels) + 2)
    fig, ax = _figure(width, 3.8)
    ax.bar(range(len(labels)), reciprocal_ranks, width=0.55, color=BAR)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=0 if len(labels) <= 20 else 90, fontsize=8)
    mean_rr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
    _style(ax, f"Reciprocal rank of the gold chunk per case (MRR = {mean_rr:.3f})", "Benchmark case",
           "Reciprocal rank")
    ax.set_ylim(0, 1.05)
    return _save(fig, path)
