"""Draw the three figures the report refers to, from the report files only.

Nothing is recomputed here and nothing is typed in by hand: if a number moves in
``reports/``, the picture moves with it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

INK = "#1f2933"
MUTED = "#9aa5b1"
ACCENT = "#2f6f9f"
WARM = "#b7791f"
ALERT = "#9b2c2c"

METHOD_COLOUR = {"greedy": MUTED, "anneal": WARM, "hyper": ACCENT}
METHOD_LABEL = {
    "greedy": "planner rule",
    "anneal": "simulated annealing",
    "hyper": "hyper-heuristic",
}


def _style(axes) -> None:
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_color(MUTED)
    axes.spines["bottom"].set_color(MUTED)
    axes.tick_params(colors=INK, labelsize=9)
    axes.grid(axis="y", color=MUTED, alpha=0.25, linewidth=0.7)
    axes.set_axisbelow(True)


def method_chart(report: dict) -> None:
    by_size = report["methods"]["by_size"]
    sizes = sorted(by_size, key=int)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    methods = sorted(
        report["methods"]["mean_gap"], key=lambda m: report["methods"]["mean_gap"][m]
    )
    means = [report["methods"]["mean_gap"][m] for m in methods]
    left.bar(
        [METHOD_LABEL[m] for m in methods],
        means,
        color=[METHOD_COLOUR[m] for m in methods],
        width=0.6,
    )
    for index, value in enumerate(means):
        left.text(index, value, f"{value:.1f}%", ha="center", va="bottom",
                  fontsize=9, color=INK)
    left.set_ylabel("mean gap to published best known (%)", fontsize=9, color=INK)
    left.set_title("Across every instance", fontsize=10, color=INK, loc="left")
    _style(left)

    for method in methods:
        right.plot(
            [int(size) for size in sizes],
            [by_size[size][method] for size in sizes],
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=METHOD_COLOUR[method],
            label=METHOD_LABEL[method],
        )
    right.set_xlabel("customers", fontsize=9, color=INK)
    right.set_ylabel("mean gap (%)", fontsize=9, color=INK)
    right.set_title("By problem size", fontsize=10, color=INK, loc="left")
    right.legend(frameon=False, fontsize=9)
    _style(right)

    figure.suptitle(
        "Smaller is better: distance from the published best-known cost",
        fontsize=12, color=INK, x=0.02, ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(REPORTS / "method_gaps.png", dpi=170)
    plt.close(figure)


def reliability_chart(report: dict) -> None:
    curve = pd.DataFrame(report["reliability"]["curve"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    width = 0.35
    positions = range(len(curve))
    left.bar(
        [p - width / 2 for p in positions],
        curve["planned_cost"],
        width=width,
        color=MUTED,
        label="cost the plan claims",
    )
    left.bar(
        [p + width / 2 for p in positions],
        curve["realised_cost"],
        width=width,
        color=ACCENT,
        label="cost the week actually incurs",
    )
    left.set_xticks(list(positions))
    left.set_xticklabels([f"{value:g}" for value in curve["safety_periods"]])
    left.set_xlabel("periods of cover each tank must keep", fontsize=9, color=INK)
    left.set_ylabel("cost", fontsize=9, color=INK)
    left.set_title("The plan that wins on paper is the dearest to run",
                   fontsize=10, color=INK, loc="left")
    left.legend(frameon=False, fontsize=9)
    _style(left)

    by_spread = pd.DataFrame(report["reliability"]["by_spread"])
    for safety, group in by_spread.groupby("safety_periods"):
        group = group.sort_values("spread")
        right.plot(
            group["spread"],
            group["stockout_rate"] * 100,
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=ALERT if safety == 0.0 else None,
            label=f"{safety:g} period{'' if safety == 1 else 's'} of cover",
        )
    right.set_xlabel("how far real consumption strays from the plan", fontsize=9, color=INK)
    right.set_ylabel("customer-periods run dry (%)", fontsize=9, color=INK)
    right.set_title("Reliability against consumption spread", fontsize=10, color=INK, loc="left")
    right.legend(frameon=False, fontsize=8)
    _style(right)

    figure.suptitle(
        "What the digital twin shows that the benchmark cannot",
        fontsize=12, color=INK, x=0.02, ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(REPORTS / "reliability.png", dpi=170)
    plt.close(figure)


def heuristic_chart(report: dict) -> None:
    shares = report.get("heuristics", {}).get("accepted_share")
    if not shares:
        return
    frame = pd.DataFrame(shares).fillna(0.0)
    frame = frame.sort_values("hyper" if "hyper" in frame else frame.columns[0])

    figure, axes = plt.subplots(figsize=(8.5, 4.6))
    offsets = {"hyper": -0.2, "anneal": 0.2}
    for method in frame.columns:
        axes.barh(
            [index + offsets.get(method, 0.0) for index in range(len(frame))],
            frame[method] * 100,
            height=0.38,
            color=METHOD_COLOUR.get(method, MUTED),
            label=METHOD_LABEL.get(method, method),
        )
    axes.set_yticks(range(len(frame)))
    axes.set_yticklabels(frame.index, fontsize=9)
    axes.set_xlabel("share of accepted moves (%)", fontsize=9, color=INK)
    axes.set_title(
        "What each search came to rely on, given the same ten moves",
        fontsize=11, color=INK, loc="left",
    )
    axes.legend(frameon=False, fontsize=9)
    _style(axes)
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", color=MUTED, alpha=0.25, linewidth=0.7)
    figure.tight_layout()
    figure.savefig(REPORTS / "heuristic_use.png", dpi=170)
    plt.close(figure)


def main() -> None:
    report = json.loads((REPORTS / "report.json").read_text())
    method_chart(report)
    reliability_chart(report)
    heuristic_chart(report)
    print("wrote method_gaps.png, reliability.png, heuristic_use.png")


if __name__ == "__main__":
    main()
