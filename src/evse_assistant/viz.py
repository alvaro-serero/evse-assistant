"""Figures for the interface (bonus: uncertainty gauge, cluster and mass views)."""

from __future__ import annotations

import plotly.graph_objects as go

from .uncertainty import UncertaintyResult

GREEN, ORANGE, RED = "#2da44e", "#e3a008", "#cf222e"
BLUE = "#1f6feb"


def level(score: float, threshold: float) -> tuple[str, str]:
    """Traffic light: green well below the threshold, orange near it, red above it."""
    if score > threshold:
        return "red", RED
    if score > 0.75 * threshold:
        return "orange", ORANGE
    return "green", GREEN


def gauge(score: float, threshold: float, title: str = "EVSE (bits)", dark: bool = False) -> go.Figure:
    top = max(3.0, threshold * 2, score * 1.1)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"valueformat": ".2f", "suffix": " bits"},
        title={"text": title},
        gauge={
            "axis": {"range": [0, top]},
            "bar": {"color": "#e6edf3" if dark else "#30363d", "thickness": 0.3},
            "steps": [
                {"range": [0, 0.75 * threshold], "color": GREEN},
                {"range": [0.75 * threshold, threshold], "color": ORANGE},
                {"range": [threshold, top], "color": RED},
            ],
            "threshold": {"line": {"color": "white" if dark else "black", "width": 4},
                          "thickness": 0.9, "value": threshold},
        },
    ))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10),
                      template="plotly_dark" if dark else "plotly_white",
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _short(text: str, n: int = 38) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def betp_figure(result: UncertaintyResult, dark: bool = False) -> go.Figure:
    """Pignistic probability of each element, split into 'from clusters' and 'from m(THETA)'."""
    frame = result.frame
    share_theta = result.unobserved_mass / frame.frame_size if frame.frame_size else 0.0
    from_clusters = [max(b - share_theta, 0.0) for b in result.betp]
    labels = [f"θ{i + 1}: {_short(name)}" for i, name in enumerate(frame.elements)]
    fig = go.Figure()
    fig.add_bar(y=labels, x=from_clusters, orientation="h", name="from observed clusters", marker_color=BLUE)
    fig.add_bar(y=labels, x=[share_theta] * frame.frame_size, orientation="h",
                name="share of m(Θ) (unobserved answers)", marker_color="#8b949e")
    fig.update_layout(barmode="stack", height=90 + 38 * frame.frame_size, xaxis_title="BetP(θ)",
                      yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=30, b=40),
                      legend=dict(orientation="h", y=1.12), template="plotly_dark" if dark else "plotly_white",
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def mass_figure(result: UncertaintyResult, dark: bool = False) -> go.Figure:
    """Mass of each focal set, with the unobserved mass m(Θ) highlighted."""
    frame = result.frame
    labels, values, colors = [], [], []
    for c in range(frame.n_clusters):
        focal = frame.cluster_sets[c]
        elems = "{" + ", ".join(f"θ{e + 1}" for e in sorted(focal)) + "}"
        labels.append(f"{_short(frame.cluster_name(c), 28)} {elems}")
        values.append(result.cluster_probs[c])
        colors.append(ORANGE if len(focal) > 1 else BLUE)
    labels.append("Θ: unobserved answers")
    values.append(result.unobserved_mass)
    colors.append("#8b949e")
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.5, marker_colors=colors, sort=False,
                           textinfo="percent"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                      template="plotly_dark" if dark else "plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(font=dict(size=11)))
    return fig


def hierarchy_dot(result: UncertaintyResult, dark: bool = False) -> str:
    """Graphviz DOT of the frame: THETA at the top, clusters, filling and tail elements below."""
    frame = result.frame
    fg = "#e6edf3" if dark else "#1f2328"
    edge = "#8b949e"

    def esc(s: str) -> str:
        return s.replace('"', "'")

    lines = ["digraph G {", "rankdir=TB;", 'bgcolor="transparent";',
             f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fontcolor="{fg}", color="{edge}"];',
             f'edge [color="{edge}", arrowhead=none];',
             f'theta [label="Θ: any answer\\nm(Θ) = {result.unobserved_mass:.3f}", fillcolor="#8b949e55"];']
    # Map element index -> cluster that is exactly that singleton (if any).
    singleton_cluster = {next(iter(s)): c for c, s in enumerate(frame.cluster_sets) if len(s) == 1}
    for c in range(frame.n_clusters):
        focal = frame.cluster_sets[c]
        color = "#e3a00855" if len(focal) > 1 else "#1f6feb44"
        elems = ", ".join(f"θ{e + 1}" for e in sorted(focal))
        lines.append(f'c{c} [label="{esc(_short(frame.cluster_name(c), 40))}\\n{{{elems}}}\\n'
                     f'm = {result.cluster_probs[c]:.3f}", fillcolor="{color}"];')
    # Elements that are not a cluster's own singleton (filling elements and the tail).
    for e, name in enumerate(frame.elements):
        if e not in singleton_cluster:
            lines.append(f'e{e} [label="θ{e + 1}: {esc(_short(name, 40))}\\nm = 0", '
                         f'fillcolor="transparent", style="rounded,dashed"];')
    # Edges: each node hangs under the smallest set that strictly contains it.
    nodes = [(f"c{c}", frame.cluster_sets[c]) for c in range(frame.n_clusters)]
    nodes += [(f"e{e}", frozenset({e})) for e in range(frame.frame_size) if e not in singleton_cluster]
    for name, cover in nodes:
        parents = [(n, s) for n, s in nodes if cover < s]
        parent = min(parents, key=lambda ns: len(ns[1]))[0] if parents else "theta"
        lines.append(f"{parent} -> {name};")
    lines.append("}")
    return "\n".join(lines)
