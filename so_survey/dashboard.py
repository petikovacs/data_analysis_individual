"""Interactive single-file HTML dashboard (Plotly) for a non-specialist audience."""

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import plotly.offline

from so_survey import config
from so_survey.theme import DARK, FONT, HIGHLIGHT_COUNTRY, LIGHT

DASHBOARD_HTML = config.RESULTS_DIR / "dashboard.html"
THEMES = {"light": LIGHT, "dark": DARK}
EFFECT_GROUPS = [
    "Role (vs back-end developer)",
    "Work arrangement (vs in-person)",
    "Company size (vs 20-99 employees)",
    "Education (vs bachelor's)",
]


def _layout(T: dict, height: int, **kwargs) -> dict:
    axis = {
        "gridcolor": T["grid"], "linecolor": T["axis"], "zerolinecolor": T["axis"],
        "tickfont": {"color": T["text_secondary"]}, "title": {"font": {"color": T["text_secondary"], "size": 12}},
        "automargin": True, "fixedrange": True,
    }
    layout = {
        "template": "none",
        "height": height,
        "margin": {"l": 10, "r": 30, "t": 10, "b": 10},
        "paper_bgcolor": T["surface"],
        "plot_bgcolor": T["surface"],
        "font": {"family": FONT, "color": T["text"], "size": 13},
        "hoverlabel": {"bgcolor": T["surface"], "bordercolor": T["axis"], "font": {"color": T["text"], "family": FONT}},
        "xaxis": {**axis, "showgrid": True},
        "yaxis": {**axis, "showgrid": False, "tickfont": {"color": T["text"]}},
        "showlegend": False,
        "barcornerradius": 4,
        "bargap": 0.3,
    }
    for key, value in kwargs.items():
        if key in ("xaxis", "yaxis"):
            layout[key] = {**layout[key], **value}
        else:
            layout[key] = value
    return layout


def country_chart(data: pd.DataFrame, T: dict, highlight: str = HIGHLIGHT_COUNTRY) -> go.Figure:
    """Median salary per country as horizontal bars, one country highlighted."""
    colors = [T["series_2"] if c == highlight else T["muted"] for c in data["country"]]
    fig = go.Figure(go.Bar(
        x=data["median"], y=data["label"], orientation="h", marker={"color": colors},
        customdata=data[["p25", "p75", "n", "rank"]].to_numpy(),
        hovertemplate=("<b>%{y}</b> (#%{customdata[3]})<br>Median: $%{x:,.0f}<br>"
                       "Middle half earns $%{customdata[0]:,.0f} – $%{customdata[1]:,.0f}<br>"
                       "Responses: %{customdata[2]:,}<extra></extra>"),
    ))
    fig.update_layout(_layout(T, 820, xaxis={"tickprefix": "$", "tickformat": ",.0s", "title": {"text": "Median annual salary (USD)"}},
                              yaxis={"autorange": "reversed"}, bargap=0.25))
    return fig


def explained_chart(data: pd.DataFrame, T: dict) -> go.Figure:
    """Share of salary differences explained by country versus everything else."""
    colors = [T["series_1"]] * len(data)
    fig = go.Figure(go.Bar(
        x=data["r2"] * 100, y=data["model"], orientation="h", marker={"color": colors},
        text=[f"{v:.0%}" for v in data["r2"]], textposition="outside", cliponaxis=False,
        textfont={"color": T["text"]},
        hovertemplate="<b>%{y}</b><br>Explains %{x:.1f}% of the variation in log salary<extra></extra>",
    ))
    fig.update_layout(_layout(T, 200, xaxis={"range": [0, 70], "ticksuffix": "%", "title": {"text": "Share of salary differences explained (R²)"}},
                              yaxis={"autorange": "reversed"}))
    return fig


def experience_chart(data: pd.DataFrame, peak_years: float, T: dict) -> go.Figure:
    """Predicted salary growth with experience, peak marked."""
    peak = data.iloc[(data["years"] - peak_years).abs().argmin()]
    fig = go.Figure([
        go.Scatter(x=data["years"], y=data["salary_vs_start_pct"], mode="lines",
                   line={"color": T["series_1"], "width": 2},
                   hovertemplate="After %{x} years: <b>+%{y:.0f}%</b> vs a newcomer<extra></extra>"),
        go.Scatter(x=[peak["years"]], y=[peak["salary_vs_start_pct"]], mode="markers+text",
                   marker={"color": T["series_1"], "size": 10, "line": {"color": T["surface"], "width": 2}},
                   text=[f"Peak after ~{peak_years:.0f} years: +{peak['salary_vs_start_pct']:.0f}%"],
                   textposition="top center", textfont={"color": T["text"]}, hoverinfo="skip"),
    ])
    fig.update_layout(_layout(T, 360, hovermode="x",
                              xaxis={"title": {"text": "Years of professional experience"}, "showgrid": False,
                                     "showspikes": True, "spikecolor": T["axis"], "spikethickness": 1, "spikedash": "solid"},
                              yaxis={"ticksuffix": "%", "showgrid": True, "range": [0, peak["salary_vs_start_pct"] * 1.2],
                                     "tickfont": {"color": T["text_secondary"]}}))
    return fig


def _forest(data: pd.DataFrame, label: str, value: str, T: dict, reference: float,
            hover: str, height: int, xaxis: dict) -> go.Figure:
    significant = (data["ci_low"] > reference) | (data["ci_high"] < reference)
    traces = []
    for is_sig in (True, False):
        part = data[significant == is_sig]
        traces.append(go.Scatter(
            x=part[value], y=part[label], mode="markers",
            error_x={"type": "data", "symmetric": False, "array": part["ci_high"] - part[value],
                     "arrayminus": part[value] - part["ci_low"], "color": T["series_1"], "thickness": 2, "width": 0},
            marker={"size": 10, "color": T["series_1"] if is_sig else T["surface"],
                    "line": {"color": T["surface"] if is_sig else T["series_1"], "width": 2}},
            customdata=part[["ci_low", "ci_high"]].to_numpy(),
            name="Significant (p < 0.05)" if is_sig else "Not significant",
            hovertemplate=hover,
        ))
    fig = go.Figure(traces)
    fig.add_vline(x=reference, line={"color": T["axis"], "width": 1})
    fig.update_layout(_layout(T, height, xaxis=xaxis,
                              yaxis={"categoryorder": "array", "categoryarray": list(data[label])[::-1]},
                              showlegend=True,
                              legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1, "xanchor": "right",
                                      "font": {"color": T["text_secondary"], "size": 12}}))
    return fig


def effects_chart(data: pd.DataFrame, group: str, T: dict) -> go.Figure:
    """Salary effects for one group of factors with 95% CI."""
    part = data[data["group"] == group]
    return _forest(part, "label", "effect_pct", T, 0,
                   "<b>%{y}</b><br>%{x:+.1f}% salary<br>95% CI %{customdata[0]:+.1f}% to %{customdata[1]:+.1f}%<extra></extra>",
                   110 + 34 * len(part),
                   {"ticksuffix": "%", "range": [min(-20, data["ci_low"].min() - 2), data["ci_high"].max() + 2],
                    "title": {"text": "Difference in salary, all other factors equal"}})


def remote_chart(data: pd.DataFrame, T: dict) -> go.Figure:
    """Remote premium in the pooled, Europe-only and USA-only models."""
    data = data.assign(label=data["sample"] + " (n=" + data["n"].map("{:,}".format) + ")")
    fig = _forest(data, "label", "effect_pct", T, 0,
                  "<b>%{y}</b><br>Fully remote earns %{x:+.1f}% vs in-person<br>95% CI %{customdata[0]:+.1f}% to %{customdata[1]:+.1f}%<extra></extra>",
                  220, {"ticksuffix": "%", "range": [0, 40], "title": {"text": "Salary premium of fully remote vs in-person work"}})
    fig.update_layout(showlegend=False)
    return fig


def ai_frequency_chart(data: pd.DataFrame, T: dict) -> go.Figure:
    """How often developers use AI tools (ordinal ramp)."""
    fig = go.Figure(go.Bar(
        x=data["pct"], y=data["ai_frequency"].astype(str), orientation="h", marker={"color": T["ramp"]},
        text=[f"{v:.1f}%" for v in data["pct"]], textposition="outside", cliponaxis=False,
        textfont={"color": T["text"]}, customdata=data["n"],
        hovertemplate="<b>%{y}</b><br>%{x:.1f}% of developers (%{customdata:,})<extra></extra>",
    ))
    fig.update_layout(_layout(T, 280, xaxis={"ticksuffix": "%", "range": [0, 60]}, yaxis={"autorange": "reversed"}))
    return fig


def ai_experience_chart(data: pd.DataFrame, T: dict) -> go.Figure:
    """AI-use rate per experience band."""
    fig = go.Figure(go.Bar(
        x=data["experience_band"], y=data["ai_use_pct"], marker={"color": T["series_1"]},
        text=[f"{v:.0f}%" for v in data["ai_use_pct"]], textposition="outside", cliponaxis=False,
        textfont={"color": T["text"]}, customdata=data["n"],
        hovertemplate="<b>%{x} years</b><br>%{y:.1f}% use AI tools<br>%{customdata:,} developers<extra></extra>",
    ))
    fig.update_layout(_layout(T, 320, xaxis={"title": {"text": "Years of professional experience"}, "showgrid": False, "type": "category"},
                              yaxis={"ticksuffix": "%", "range": [0, 100], "showgrid": True,
                                     "tickfont": {"color": T["text_secondary"]}}))
    return fig


def ai_odds_chart(data: pd.DataFrame, T: dict) -> go.Figure:
    """Odds ratios of AI use by role versus back-end developers (log scale)."""
    return _forest(data, "label", "odds_ratio", T, 1,
                   "<b>%{y}</b><br>%{x:.2f}× the odds of a back-end developer<br>95% CI %{customdata[0]:.2f}× to %{customdata[1]:.2f}×<extra></extra>",
                   110 + 34 * len(data),
                   {"type": "log", "tickvals": [0.25, 0.5, 1, 2, 4], "ticktext": ["0.25×", "0.5×", "1×", "2×", "4×"],
                    "range": [-0.65, 0.65], "title": {"text": "Odds of using AI tools vs back-end developers (log scale)"}})


def ordinal(n: int) -> str:
    """English ordinal number: 1st, 2nd, 3rd, 11th, 22nd."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _table(df: pd.DataFrame, formats: dict[str, str]) -> str:
    head = "".join(f"<th>{html.escape(name)}</th>" for name in formats)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for (name, fmt), column in zip(formats.items(), df.columns):
            value = row[column]
            text = fmt.format(value) if fmt and pd.notna(value) else ("" if pd.isna(value) else str(value))
            cells.append(f"<td>{html.escape(text)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<details><summary>Show data</summary><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></details>"


def _figures(data: dict, T: dict) -> dict[str, dict]:
    figs = {
        "country": country_chart(data["country_medians"], T),
        "explained": explained_chart(data["explained_variance"], T),
        "experience": experience_chart(data["experience_curve"], data["peak_years"], T),
        "remote": remote_chart(data["remote_robustness"], T),
        "ai_frequency": ai_frequency_chart(data["ai_frequency"], T),
        "ai_experience": ai_experience_chart(data["ai_by_experience"], T),
        "ai_odds": ai_odds_chart(data["ai_odds_by_role"], T),
    }
    for i, group in enumerate(EFFECT_GROUPS):
        figs[f"effects_{i}"] = effects_chart(data["salary_effects"], group, T)
    return {name: json.loads(pio.to_json(fig, validate=False)) for name, fig in figs.items()}


def render(data: dict, path: Path = DASHBOARD_HTML, offline: bool = False) -> Path:
    """Write the dashboard as a single HTML file.

    With ``offline`` the plotly.js library is embedded (about 4.5 MB) so the file works
    without internet; otherwise it is loaded from the Plotly CDN.
    """
    figures = {theme: _figures(data, T) for theme, T in THEMES.items()}
    countries = data["country_medians"]
    manager = data["salary_effects"].query("group == 'Manages people'").iloc[0]
    premium = data["ai_salary_premium"]
    hungary = countries.set_index("country").loc[HIGHLIGHT_COUNTRY]
    tokens = {theme: {k: T[k] for k in ("series_2", "muted")} for theme, T in THEMES.items()}
    country_info = countries.assign(
        p25=countries["p25"].round(), p75=countries["p75"].round()
    )[["country", "label", "median", "p25", "p75", "n", "rank", "effect_vs_usa_pct"]].to_dict("records")

    if offline:
        plotly_js = f"<script>{plotly.offline.get_plotlyjs()}</script>"
    else:
        plotly_js = f'<script src="https://cdn.plot.ly/plotly-{plotly.offline.get_plotlyjs_version()}.min.js" charset="utf-8"></script>'

    options = "".join(
        f'<option value="{html.escape(c)}"{" selected" if c == HIGHLIGHT_COUNTRY else ""}>{html.escape(l)}</option>'
        for c, l in sorted(zip(countries["country"], countries["label"]), key=lambda x: x[1])
    )
    effect_buttons = "".join(
        f'<button type="button" role="tab" data-group="{i}" aria-selected="{str(i == 0).lower()}">{html.escape(g.split(" (")[0])}</button>'
        for i, g in enumerate(EFFECT_GROUPS)
    )
    effect_tables = "".join(
        f'<div class="effect-table" data-group="{i}"{" hidden" if i else ""}>'
        + _table(data["salary_effects"].query("group == @g")[["label", "effect_pct", "ci_low", "ci_high", "p"]],
                 {"Factor": "", "Salary difference": "{:+.1f}%", "95% CI low": "{:+.1f}%", "95% CI high": "{:+.1f}%", "p-value": "{:.3g}"})
        + "</div>"
        for i, g in enumerate(EFFECT_GROUPS)
    )

    page = TEMPLATE.format(
        plotly_js=plotly_js,
        font=FONT,
        light_page=LIGHT["page"], light_surface=LIGHT["surface"], light_text=LIGHT["text"],
        light_text2=LIGHT["text_secondary"], light_grid=LIGHT["grid"], light_accent=LIGHT["series_1"],
        light_highlight=LIGHT["series_2"],
        dark_page=DARK["page"], dark_surface=DARK["surface"], dark_text=DARK["text"],
        dark_text2=DARK["text_secondary"], dark_grid=DARK["grid"], dark_accent=DARK["series_1"],
        dark_highlight=DARK["series_2"],
        salary_n=f"{data['salary_sample_n']:,}",
        ai_n=f"{data['ai_sample_n']:,}",
        median_salary=f"${data['median_salary']:,.0f}",
        hungary_median=f"${hungary['median']:,.0f}",
        hungary_rank=ordinal(int(hungary["rank"])),
        ranked=len(countries),
        ai_use=f"{data['ai_use_pct']:.1f}%",
        ai_premium=f"{premium['effect_pct']:+.1f}%",
        ai_premium_ci=f"{premium['ci_low']:+.1f}% to {premium['ci_high']:+.1f}%",
        country_share=f"{data['explained_variance']['r2'].iloc[0]:.0%}",
        other_share=f"{data['explained_variance']['r2'].iloc[1]:.0%}",
        peak_years=f"{data['peak_years']:.0f}",
        manager_effect=f"{manager['effect_pct']:+.1f}%",
        country_options=options,
        effect_buttons=effect_buttons,
        effect_tables=effect_tables,
        country_table=_table(countries[["label", "median", "p25", "p75", "n", "effect_vs_usa_pct"]],
                             {"Country": "", "Median": "${:,.0f}", "25th pct": "${:,.0f}", "75th pct": "${:,.0f}",
                              "Responses": "{:,}", "vs USA, all else equal": "{:+.1f}%"}),
        explained_table=_table(data["explained_variance"], {"Model": "", "R²": "{:.3f}"}),
        experience_table=_table(data["experience_curve"].iloc[::5], {"Years": "{:.0f}", "Salary vs newcomer": "{:+.1f}%"}),
        remote_table=_table(data["remote_robustness"],
                            {"Sample": "", "n": "{:,}", "Remote premium": "{:+.1f}%", "95% CI low": "{:+.1f}%", "95% CI high": "{:+.1f}%"}),
        ai_frequency_table=_table(data["ai_frequency"], {"Frequency": "", "Developers": "{:,}", "Share": "{:.1f}%"}),
        ai_experience_table=_table(data["ai_by_experience"], {"Experience (years)": "", "Developers": "{:,}", "Use AI": "{:.1f}%"}),
        ai_odds_table=_table(data["ai_odds_by_role"],
                             {"Role": "", "Odds ratio": "{:.2f}", "95% CI low": "{:.2f}", "95% CI high": "{:.2f}", "p-value": "{:.3g}"}),
        figures_json=json.dumps(figures, separators=(",", ":")),
        countries_json=json.dumps(country_info, separators=(",", ":")),
        tokens_json=json.dumps(tokens),
        highlight=HIGHLIGHT_COUNTRY,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What drives developer salaries and AI use? – Stack Overflow Survey 2025</title>
{plotly_js}
<style>
:root {{
  color-scheme: light;
  --page: {light_page}; --surface: {light_surface}; --text: {light_text}; --text-2: {light_text2};
  --line: {light_grid}; --accent: {light_accent}; --highlight: {light_highlight};
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --page: {dark_page}; --surface: {dark_surface}; --text: {dark_text}; --text-2: {dark_text2};
  --line: {dark_grid}; --accent: {dark_accent}; --highlight: {dark_highlight};
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--page); color: var(--text); font: 15px/1.5 {font}; }}
main {{ max-width: 1100px; margin: 0 auto; padding: 24px 20px 48px; }}
header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }}
h1 {{ font-size: 28px; line-height: 1.2; margin: 0 0 6px; }}
h2 {{ font-size: 21px; margin: 40px 0 4px; }}
h3 {{ font-size: 16px; margin: 0 0 2px; }}
p.lead {{ color: var(--text-2); margin: 0; max-width: 760px; }}
.sub {{ color: var(--text-2); font-size: 13px; margin: 0 0 8px; }}
.takeaway {{ margin: 4px 0 16px; max-width: 820px; }}
.card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin-top: 16px; }}
.grid {{ display: grid; gap: 16px; }}
.kpis {{ grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); margin-top: 24px; }}
.kpi .value {{ font-size: 30px; font-weight: 700; line-height: 1.1; }}
.kpi .label {{ color: var(--text-2); font-size: 13px; margin-top: 4px; }}
.two {{ grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr); align-items: start; }}
@media (max-width: 820px) {{ .two {{ grid-template-columns: 1fr; }} header {{ flex-direction: column; }} }}
button, select {{ font: inherit; color: var(--text); background: var(--surface); border: 1px solid var(--line);
  border-radius: 8px; padding: 6px 12px; cursor: pointer; }}
button:focus-visible, select:focus-visible, summary:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 4px; }}
.tabs button[aria-selected="true"] {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
.filter {{ display: flex; align-items: center; gap: 10px; margin: 12px 0 0; flex-wrap: wrap; }}
.country-card dl {{ display: grid; grid-template-columns: auto 1fr; gap: 6px 14px; margin: 8px 0 0; }}
.country-card dt {{ color: var(--text-2); }}
.country-card dd {{ margin: 0; font-weight: 600; }}
.country-card .name {{ font-size: 22px; font-weight: 700; color: var(--text); border-left: 4px solid var(--highlight); padding-left: 10px; }}
details {{ margin-top: 8px; }}
summary {{ cursor: pointer; color: var(--text-2); font-size: 13px; }}
table {{ border-collapse: collapse; margin-top: 8px; font-size: 13px; font-variant-numeric: tabular-nums; width: 100%; }}
th, td {{ text-align: left; padding: 4px 10px 4px 0; border-bottom: 1px solid var(--line); }}
th {{ color: var(--text-2); font-weight: 600; }}
.note {{ color: var(--text-2); font-size: 13px; }}
footer {{ margin-top: 48px; color: var(--text-2); font-size: 13px; border-top: 1px solid var(--line); padding-top: 16px; }}
</style>
</head>
<body>
<main>
<header>
  <div>
    <h1>What drives developer salaries and AI use?</h1>
    <p class="lead">Findings from the Stack Overflow Developer Survey 2025. Salaries: {salary_n} employed professional
      developers. AI use: {ai_n} professional developers. Hover over any chart for details.</p>
  </div>
  <button type="button" id="theme-toggle" aria-label="Switch colour theme">Dark mode</button>
</header>

<section class="grid kpis" aria-label="Key numbers">
  <div class="card kpi"><div class="value">{median_salary}</div><div class="label">Median annual salary of a professional developer (USD)</div></div>
  <div class="card kpi"><div class="value">{hungary_median}</div><div class="label">Median in Hungary – {hungary_rank} of {ranked} countries</div></div>
  <div class="card kpi"><div class="value">{ai_use}</div><div class="label">of developers use AI tools at least monthly</div></div>
  <div class="card kpi"><div class="value">{ai_premium}</div><div class="label">higher salary for AI users, all else equal (95% CI {ai_premium_ci})</div></div>
</section>

<h2>1. Where you work matters most</h2>
<p class="takeaway">The country alone explains <b>{country_share}</b> of the differences in salary – more than role, experience,
  work arrangement, company size and education together (<b>{other_share}</b>). Pick a country to compare.</p>
<div class="filter"><label for="country-select">Highlight country</label>
  <select id="country-select">{country_options}</select></div>
<div class="grid two">
  <div class="card">
    <h3>Median annual salary by country</h3>
    <p class="sub">USD; countries with at least 100 responses</p>
    <div id="chart-country" role="img" aria-label="Bar chart of median salary by country"></div>
    {country_table}
  </div>
  <div class="grid">
    <div class="card country-card" aria-live="polite">
      <div class="name" id="cc-name"></div>
      <dl>
        <dt>Median salary</dt><dd id="cc-median"></dd>
        <dt>Middle half earns</dt><dd id="cc-range"></dd>
        <dt>Rank</dt><dd id="cc-rank"></dd>
        <dt>Responses</dt><dd id="cc-n"></dd>
        <dt>vs USA, same profile</dt><dd id="cc-effect"></dd>
      </dl>
      <p class="note">“Same profile” compares developers with the same experience, role, work arrangement,
        company size and education.</p>
    </div>
    <div class="card">
      <h3>How much does each part explain?</h3>
      <p class="sub">Share of salary differences explained (R²)</p>
      <div id="chart-explained" role="img" aria-label="Bar chart of explained variance"></div>
      {explained_table}
    </div>
  </div>
</div>

<h2>2. Experience pays – with diminishing returns</h2>
<p class="takeaway">Salary rises fastest in the first years (about +7% per year), slows down after ten, and peaks after
  about <b>{peak_years} years</b> in the profession.</p>
<div class="card">
  <h3>Predicted salary compared with a newcomer</h3>
  <p class="sub">Same country, role, work arrangement, company size and education</p>
  <div id="chart-experience" role="img" aria-label="Line chart of salary growth with experience"></div>
  {experience_table}
</div>

<h2>3. Role, remote work and company size</h2>
<p class="takeaway">Managers and executives, remote workers and employees of large companies earn more than comparable
  colleagues. Managing people <i>without</i> a management role adds little ({manager_effect}, not significant).</p>
<div class="card">
  <h3>Salary difference by factor</h3>
  <p class="sub">Each dot compares with the reference group; the line is the 95% confidence interval. Hollow dots are not statistically significant.</p>
  <div class="tabs" role="tablist" aria-label="Factor">{effect_buttons}</div>
  <div id="chart-effects" role="img" aria-label="Dot plot of salary effects"></div>
  {effect_tables}
</div>
<div class="card">
  <h3>Is the remote premium just a country effect?</h3>
  <p class="sub">Remote developers live in richer countries more often. Within the USA or within Europe alone the premium is
    smaller, but it does not disappear.</p>
  <div id="chart-remote" role="img" aria-label="Dot plot of the remote premium by sample"></div>
  {remote_table}
</div>

<h2>4. Who uses AI tools?</h2>
<p class="takeaway">Half of all developers use AI tools every day. Use falls with experience and differs by role:
  AI/ML engineers and managers use them most, embedded and desktop developers least.</p>
<div class="grid two">
  <div class="card">
    <h3>How often developers use AI tools</h3>
    <p class="sub">n = {ai_n}</p>
    <div id="chart-ai_frequency" role="img" aria-label="Bar chart of AI use frequency"></div>
    {ai_frequency_table}
  </div>
  <div class="card">
    <h3>AI use by years of experience</h3>
    <p class="sub">Share using AI tools at least monthly</p>
    <div id="chart-ai_experience" role="img" aria-label="Bar chart of AI use by experience"></div>
    {ai_experience_table}
  </div>
</div>
<div class="card">
  <h3>AI use by role</h3>
  <p class="sub">Odds of using AI tools compared with back-end developers, all other factors equal. 2× means twice the odds.</p>
  <div id="chart-ai_odds" role="img" aria-label="Dot plot of AI use odds ratios by role"></div>
  {ai_odds_table}
</div>

<h2>5. Do AI users earn more?</h2>
<div class="card">
  <p class="takeaway" style="margin:0">Developers who use AI tools earn <b>{ai_premium}</b> more than comparable non-users
    (95% confidence interval {ai_premium_ci}). This is an association, not proof that AI tools raise pay: developers who adopt new
    tools early may differ in ways the survey does not measure.</p>
</div>

<footer>
  Data: Stack Overflow Developer Survey 2025 (self-selected online sample, salaries converted to USD).
  Methods: OLS regression on log salary with robust standard errors; logistic regression for AI use.
  Reference groups: USA, back-end developer, in-person work, 20–99 employees, bachelor's degree.
  Generated by <code>scripts/make_figures.py</code>.
</footer>
</main>
<script>
const FIGURES = {figures_json};
const COUNTRIES = {countries_json};
const TOKENS = {tokens_json};
const CONFIG = {{displaylogo: false, responsive: true, modeBarButtonsToRemove: ["select2d", "lasso2d", "zoom2d", "pan2d", "zoomIn2d", "zoomOut2d", "autoScale2d"]}};
const root = document.documentElement;
let theme = localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
let country = "{highlight}";
let effectGroup = 0;

function draw(id, fig) {{
  Plotly.react("chart-" + id, fig.data, fig.layout, CONFIG);
}}

function countryColors() {{
  return [COUNTRIES.map(c => c.country === country ? TOKENS[theme].series_2 : TOKENS[theme].muted)];
}}

function renderCountryCard() {{
  const c = COUNTRIES.find(x => x.country === country);
  const usd = v => "$" + Math.round(v).toLocaleString("en-US");
  document.getElementById("cc-name").textContent = c.label;
  document.getElementById("cc-median").textContent = usd(c.median);
  document.getElementById("cc-range").textContent = usd(c.p25) + " – " + usd(c.p75);
  document.getElementById("cc-rank").textContent = c.rank + " of " + COUNTRIES.length;
  document.getElementById("cc-n").textContent = c.n.toLocaleString("en-US");
  const e = c.effect_vs_usa_pct;
  document.getElementById("cc-effect").textContent = c.country === "United States of America" ? "reference" : (e > 0 ? "+" : "") + e.toFixed(1) + "%";
}}

function renderAll() {{
  root.dataset.theme = theme;
  document.getElementById("theme-toggle").textContent = theme === "dark" ? "Light mode" : "Dark mode";
  const figs = FIGURES[theme];
  for (const id of ["country", "explained", "experience", "remote", "ai_frequency", "ai_experience", "ai_odds"]) draw(id, figs[id]);
  draw("effects", figs["effects_" + effectGroup]);
  Plotly.restyle("chart-country", {{"marker.color": countryColors()}});
  renderCountryCard();
}}

document.getElementById("theme-toggle").addEventListener("click", () => {{
  theme = theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", theme);
  renderAll();
}});
document.getElementById("country-select").addEventListener("change", e => {{
  country = e.target.value;
  Plotly.restyle("chart-country", {{"marker.color": countryColors()}});
  renderCountryCard();
}});
document.querySelectorAll(".tabs button").forEach(btn => btn.addEventListener("click", () => {{
  effectGroup = Number(btn.dataset.group);
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", String(b === btn)));
  document.querySelectorAll(".effect-table").forEach(t => t.hidden = t.dataset.group !== btn.dataset.group);
  draw("effects", FIGURES[theme]["effects_" + effectGroup]);
}}));
renderAll();
</script>
</body>
</html>
"""
