"""Colour tokens shared by the static figures and the dashboard.

Categorical slots, the ordinal ramp and both surfaces were checked with a
colour-vision-deficiency validator in light and dark mode.
"""

LIGHT = {
    "surface": "#ffffff",
    "page": "#f9f9f9",
    "text": "#191919",
    "text_secondary": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "muted": "#c4c4c4",
    "series_1": "#257de0",
    "series_2": "#f47230",
    "series_3": "#00b894",
    "ramp": ["#0e3d7e", "#1757ac", "#2370cd", "#519ced", "#84b9f3"],
}

DARK = {
    "surface": "#191919",
    "page": "#0b0b0b",
    "text": "#efefef",
    "text_secondary": "#9c9c9c",
    "grid": "#303030",
    "axis": "#474747",
    "muted": "#4a4a4a",
    "series_1": "#338ced",
    "series_2": "#e76624",
    "series_3": "#00a888",
    "ramp": ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"],
}

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
HIGHLIGHT_COUNTRY = "Hungary"
