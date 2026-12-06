"""Static figures (PNG, matplotlib) for the README, notebook and presentation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from so_survey import config
from so_survey.theme import HIGHLIGHT_COUNTRY, LIGHT

T = LIGHT
DPI = 200

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": T["axis"],
    "axes.labelcolor": T["text_secondary"],
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": T["text"],
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": T["grid"],
    "grid.linewidth": 0.6,
    "xtick.color": T["text_secondary"],
    "ytick.color": T["text"],
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "figure.facecolor": T["surface"],
    "axes.facecolor": T["surface"],
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

_usd_k = FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k")
_signed_pct = FuncFormatter(lambda v, _: f"{v:+.0f}%" if round(v) else "0%")


def _title(fig: plt.Figure, title: str, subtitle: str | None = None) -> None:
    texts = [fig.text(0.0, 1.0, title, fontsize=11, fontweight="bold", color=T["text"], ha="left", va="bottom")]
    if subtitle:
        texts.append(fig.text(0.0, 0.995, subtitle, fontsize=8.5, color=T["text_secondary"], ha="left", va="top"))
    fig._header_texts = texts


def _align_header(fig: plt.Figure) -> None:
    texts = getattr(fig, "_header_texts", [])
    for text in texts:
        text.set_visible(False)
    renderer = fig.canvas.get_renderer()
    left = fig.get_tightbbox(renderer).x0 / fig.get_figwidth()
    for text in texts:
        text.set_x(left)
        text.set_visible(True)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _align_header(fig)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def country_medians(data: pd.DataFrame, path: Path) -> Path:
    """Fig 1: median salary per country, Hungary highlighted."""
    data = data.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 7.5))
    colors = [T["series_2"] if c == HIGHLIGHT_COUNTRY else T["muted"] for c in data["country"]]
    ax.barh(data["label"], data["median"], color=colors, height=0.72)
    ax.xaxis.set_major_formatter(_usd_k)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.margins(y=0.01)
    for _, row in data.iterrows():
        if row["country"] in (HIGHLIGHT_COUNTRY, "United States of America", "India", "Germany"):
            ax.text(row["median"] + 2000, row["label"], f"${row['median']:,.0f}", va="center",
                    fontsize=8, color=T["text"], fontweight="bold" if row["country"] == HIGHLIGHT_COUNTRY else None)
    for label in ax.get_yticklabels():
        if label.get_text() == HIGHLIGHT_COUNTRY:
            label.set_fontweight("bold")
    _title(fig, "Fig. 1 – Median annual salary by country",
           "Professional developers, employed; USD; countries with at least 100 responses")
    return _save(fig, path)


def experience_curve(data: pd.DataFrame, peak_years: float, path: Path) -> Path:
    """Fig 2: predicted salary growth with experience."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(data["years"], data["salary_vs_start_pct"], color=T["series_1"], linewidth=2)
    peak = data.iloc[(data["years"] - peak_years).abs().argmin()]
    ax.plot(peak["years"], peak["salary_vs_start_pct"], "o", color=T["series_1"], markersize=7,
            markeredgecolor=T["surface"], markeredgewidth=2)
    ax.annotate(f"Peak after ~{peak_years:.0f} years: +{peak['salary_vs_start_pct']:.0f}%",
                (peak["years"], peak["salary_vs_start_pct"]), xytext=(0, 10), textcoords="offset points",
                ha="center", fontsize=8.5, color=T["text"])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Years of professional experience")
    ax.set_ylim(0, peak["salary_vs_start_pct"] * 1.15)
    ax.grid(axis="x", visible=False)
    _title(fig, "Fig. 2 – Salary growth with experience",
           "Predicted salary relative to a developer with no experience, all other factors equal (OLS)")
    return _save(fig, path)


def _forest(ax: plt.Axes, data: pd.DataFrame, value: str, color: str, reference: float) -> None:
    y = range(len(data))[::-1]
    significant = (data["ci_low"] > reference) | (data["ci_high"] < reference)
    ax.hlines(list(y), data["ci_low"], data["ci_high"], color=color, linewidth=1.5)
    ax.scatter([v for v, s in zip(data[value], significant) if s], [i for i, s in zip(y, significant) if s],
               s=36, color=color, edgecolor=T["surface"], linewidth=1.5, zorder=3, label="Significant (p < 0.05)")
    ax.scatter([v for v, s in zip(data[value], significant) if not s], [i for i, s in zip(y, significant) if not s],
               s=36, color=T["surface"], edgecolor=color, linewidth=1.5, zorder=3, label="Not significant")
    ax.axvline(reference, color=T["axis"], linewidth=1)
    ax.set_yticks(list(y), data["label"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)


def salary_effects(data: pd.DataFrame, path: Path) -> Path:
    """Fig 3: percentage salary effects with 95% CI, grouped by factor."""
    groups = list(dict.fromkeys(data["group"]))
    heights = [len(data[data["group"] == g]) + 1.2 for g in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(7, 0.24 * sum(heights) + 0.8), sharex=True,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.45})
    for ax, group in zip(axes, groups):
        _forest(ax, data[data["group"] == group], "effect_pct", T["series_1"], 0)
        ax.set_title(group, fontsize=9, fontweight="bold", loc="left", color=T["text"])
    axes[-1].xaxis.set_major_formatter(_signed_pct)
    axes[-1].set_xlabel("Difference in salary, all other factors equal (95% CI)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8, bbox_to_anchor=(1, 1.15), ncol=2)
    _title(fig, "Fig. 3 – What else moves salary?",
           "Difference vs the reference group with country, experience and all other factors held equal (OLS)")
    return _save(fig, path)


def remote_robustness(data: pd.DataFrame, path: Path) -> Path:
    """Fig 4: remote premium pooled and within the USA and Europe."""
    fig, ax = plt.subplots(figsize=(7, 2.4))
    data = data.assign(label=data["sample"] + "  (n = " + data["n"].map("{:,}".format) + ")")
    _forest(ax, data, "effect_pct", T["series_1"], 0)
    for i, row in zip(range(len(data))[::-1], data.itertuples()):
        ax.text(row.ci_high + 1, i, f"+{row.effect_pct:.1f}%", va="center", fontsize=8.5, color=T["text"])
    ax.set_xlim(0, data["ci_high"].max() + 8)
    ax.xaxis.set_major_formatter(_signed_pct)
    ax.set_xlabel("Salary premium of fully remote vs in-person work (95% CI)")
    _title(fig, "Fig. 4 – The remote premium shrinks within countries but does not vanish",
           "Full salary model re-estimated on subsamples; Europe uses Germany as the country reference")
    return _save(fig, path)


def ai_frequency(data: pd.DataFrame, path: Path) -> Path:
    """Fig 5: how often developers use AI tools."""
    fig, ax = plt.subplots(figsize=(7, 2.8))
    labels = data["ai_frequency"].astype(str)[::-1]
    ax.barh(labels, data["pct"][::-1], color=T["ramp"][::-1], height=0.65)
    for label, pct in zip(labels, data["pct"][::-1]):
        ax.text(pct + 0.8, label, f"{pct:.1f}%", va="center", fontsize=8.5, color=T["text"])
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlim(0, data["pct"].max() + 8)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    _title(fig, "Fig. 5 – How often developers use AI tools",
           f"Professional developers, n = {data['n'].sum():,}")
    return _save(fig, path)


def ai_by_experience(data: pd.DataFrame, path: Path) -> Path:
    """Fig 6: AI-use rate by experience band."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(data["experience_band"], data["ai_use_pct"], color=T["series_1"], width=0.65)
    for band, pct in zip(data["experience_band"], data["ai_use_pct"]):
        ax.text(band, pct + 1.5, f"{pct:.0f}%", ha="center", fontsize=8.5, color=T["text"])
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Years of professional experience")
    ax.grid(axis="x", visible=False)
    _title(fig, "Fig. 6 – AI use falls with years of experience",
           "Share using AI tools daily, weekly or monthly")
    return _save(fig, path)


def ai_odds_by_role(data: pd.DataFrame, n: int, path: Path) -> Path:
    """Fig 7: odds ratios of AI use by role versus back-end developers (log scale)."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    _forest(ax, data, "odds_ratio", T["series_1"], 1)
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Odds of using AI tools vs back-end developers, all other factors equal (95% CI, log scale)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    _title(fig, "Fig. 7 – AI adoption differs by role",
           f"Logit, n = {n:,}; experience, work arrangement, company size, education and country held equal")
    return _save(fig, path)


def make_all(data: dict, figures_dir: Path = config.FIGURES_DIR) -> list[Path]:
    """Render every static figure from the prepared figure data."""
    return [
        country_medians(data["country_medians"], figures_dir / "fig1_country_medians.png"),
        experience_curve(data["experience_curve"], data["peak_years"], figures_dir / "fig2_experience.png"),
        salary_effects(data["salary_effects"], figures_dir / "fig3_salary_effects.png"),
        remote_robustness(data["remote_robustness"], figures_dir / "fig4_remote_robustness.png"),
        ai_frequency(data["ai_frequency"], figures_dir / "fig5_ai_frequency.png"),
        ai_by_experience(data["ai_by_experience"], figures_dir / "fig6_ai_by_experience.png"),
        ai_odds_by_role(data["ai_odds_by_role"], data["ai_model_n"], figures_dir / "fig7_ai_odds_by_role.png"),
    ]
