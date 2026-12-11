"""Interactive (Plotly) route map and static (Matplotlib) figures."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from .distance import km_to_miles  # noqa: E402

OPT = "#257de0"      # series 1 (optimized route)
INIT = "#9c9c9c"     # recessive gray (initial route)
START = "#f47230"    # series 2 (start marker)
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def _bearing(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def _gc_points(lat1, lon1, lat2, lon2, k=24):
    """Points along the great circle (so map lines match the distance model)."""
    p1, l1, p2, l2 = map(math.radians, (lat1, lon1, lat2, lon2))
    v1 = np.array([math.cos(p1) * math.cos(l1), math.cos(p1) * math.sin(l1), math.sin(p1)])
    v2 = np.array([math.cos(p2) * math.cos(l2), math.cos(p2) * math.sin(l2), math.sin(p2)])
    om = math.acos(max(-1.0, min(1.0, float(v1 @ v2))))
    if om < 1e-12:
        return [lat1, lat2], [lon1, lon2]
    lats, lons = [], []
    for f in np.linspace(0, 1, k):
        v = (math.sin((1 - f) * om) * v1 + math.sin(f * om) * v2) / math.sin(om)
        lats.append(math.degrees(math.asin(v[2])))
        lons.append(math.degrees(math.atan2(v[1], v[0])))
    return lats, lons


def _route_trace(df, tour, D, name, color, dash, width, units):
    lats, lons, texts = [], [], []
    n = len(tour)
    for k in range(n):
        a, b = tour[k], tour[(k + 1) % n]
        la, lo = _gc_points(df.lat[a], df.lon[a], df.lat[b], df.lon[b])
        d = D[a, b] if units == "km" else km_to_miles(D[a, b])
        txt = f"{name}<br>Leg {k + 1}: {df.code[a]} → {df.code[b]}<br>{d:,.0f} {units}"
        lats += la + [None]
        lons += lo + [None]
        texts += [txt] * len(la) + [None]
    return go.Scattergeo(lat=lats, lon=lons, mode="lines", name=name, text=texts,
                         hoverinfo="text", line=dict(color=color, width=width, dash=dash))


def _arrow_trace(df, tour, name, color):
    lat, lon, ang = [], [], []
    n = len(tour)
    for k in range(n):
        a, b = tour[k], tour[(k + 1) % n]
        la, lo = _gc_points(df.lat[a], df.lon[a], df.lat[b], df.lon[b], k=3)
        lat.append(la[1])
        lon.append(lo[1])
        ang.append(_bearing(la[1], lo[1], df.lat[b], df.lon[b]))
    return go.Scattergeo(lat=lat, lon=lon, mode="markers", name=f"{name} direction",
                         hoverinfo="skip", showlegend=False,
                         marker=dict(symbol="triangle-up", size=9, color=color,
                                     angle=ang, angleref="up",
                                     line=dict(color="#ffffff", width=1)))


def route_map_html(df, D, initial, optimized, start, path, title, init_len, opt_len,
                   units="mi", topojson_url=None):
    conv = (lambda x: x) if units == "km" else km_to_miles
    order = {s: k + 1 for k, s in enumerate(optimized)}
    fig = go.Figure()
    fig.add_trace(_route_trace(df, initial, D, "Initial route (nearest neighbour)", INIT,
                               "dash", 1.5, units))
    fig.add_trace(_route_trace(df, optimized, D, "Optimized route", OPT, "solid", 2.5, units))
    fig.add_trace(_arrow_trace(df, optimized, "Optimized route", OPT))
    hover = [f"<b>{df.state[i]}</b> ({df.code[i]})<br>{df.place[i]}<br>"
             f"Stop #{order[i]} on optimized route" for i in range(len(df))]
    fig.add_trace(go.Scattergeo(
        lat=df.lat, lon=df.lon, mode="markers+text", name="States",
        text=[f"{df.code[i]}·{order[i]}" for i in range(len(df))], textposition="top right",
        textfont=dict(size=9, color=INK2), hovertext=hover, hoverinfo="text",
        marker=dict(size=8, color="#ffffff", line=dict(color=OPT, width=2))))
    fig.add_trace(go.Scattergeo(
        lat=[df.lat[start]], lon=[df.lon[start]], mode="markers", name=f"Start/end: {df.state[start]}",
        hovertext=[f"START / END: {df.state[start]}"], hoverinfo="text",
        marker=dict(size=16, symbol="star", color=START, line=dict(color="#ffffff", width=1.5))))
    vis_both = [True, True, True, True, True]
    vis_opt = [False, True, True, True, True]
    vis_init = [True, False, False, True, True]
    sub = (f"Optimized: {conv(opt_len):,.1f} {units}  ·  Initial: {conv(init_len):,.1f} {units}"
           f"  ·  Improvement: {100 * (init_len - opt_len) / init_len:.2f}%  ·  "
           f"great-circle distance, not road distance")
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>{sub}</sup>", x=0.01, y=0.98, yanchor="top",
                   font=dict(color=INK)),
        geo=dict(projection_type="conic equal area", projection_parallels=[29.5, 45.5],
                 projection_rotation=dict(lon=-115), lonaxis_range=[-170, -62],
                 lataxis_range=[16, 66], showland=True, landcolor="#f9f9f9",
                 showlakes=False, showcountries=True, countrycolor="#c2c2c2",
                 showsubunits=True, subunitcolor="#d6d6d6", coastlinecolor="#c2c2c2",
                 showocean=True, oceancolor="#ffffff"),
        legend=dict(orientation="h", y=-0.02, font=dict(color=INK2)),
        margin=dict(l=10, r=10, t=130, b=10), height=800, paper_bgcolor="#ffffff",
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif"),
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.01, xanchor="left",
                          yanchor="bottom", pad=dict(b=4), buttons=[
                              dict(label="Both", method="update", args=[{"visible": vis_both}]),
                              dict(label="Optimized", method="update", args=[{"visible": vis_opt}]),
                              dict(label="Initial", method="update", args=[{"visible": vis_init}]),
                          ])])
    config = {"displaylogo": False, "modeBarButtonsToRemove": ["toImage"]}
    if topojson_url:  # e.g. "./" when the basemap files ship beside the page
        config["topojsonURL"] = topojson_url
    fig.write_html(path, include_plotlyjs=True, full_html=True, config=config)
    finalize_html(path, title)
    return fig


def finalize_html(path, title):
    """Add a doctype, <title>, viewport and description to Plotly's HTML (idempotent)."""
    html = open(path, encoding="utf-8").read()
    if 'name="claude:search"' in html:
        return
    if html.lstrip().lower().startswith("<!doctype"):
        html = html.lstrip()[html.lstrip().index(">") + 1:]
    head = (f'<head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{title}</title>'
            '<meta name="claude:search" content="Interactive map of the shortest round trip '
            'through all 50 U.S. states under a great-circle distance model. Hover legs for '
            'distances, toggle the initial and optimized routes, and follow the arrows for '
            'direction. A traveling salesman problem route map.">')
    html = "<!DOCTYPE html>\n" + html.replace("<head>", head, 1).replace(
        '<meta charset="utf-8" />', "", 1)
    # plotly.js ships a literal U+FFFD inside JS string literals; use the equivalent
    # escape so the file is clean UTF-8 text for strict validators.
    html = html.replace("�", "\\ufffd")
    open(path, "w", encoding="utf-8").write(html)


def route_map_png(df, initial, optimized, start, path, title, units, init_len, opt_len):
    conv = (lambda x: x) if units == "km" else km_to_miles
    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=130)
    for tour, color, ls, lw, lab in [(initial, INIT, "--", 1.0, "Initial (nearest neighbour)"),
                                      (optimized, OPT, "-", 2.0, "Optimized")]:
        xs, ys = [], []
        for k in range(len(tour) + 1):
            i = tour[k % len(tour)]
            xs.append(df.lon[i])
            ys.append(df.lat[i])
        ax.plot(xs, ys, ls, color=color, lw=lw, label=lab, zorder=2 if ls == "-" else 1)
    for k in range(len(optimized)):
        a, b = optimized[k], optimized[(k + 1) % len(optimized)]
        mx, my = (df.lon[a] + df.lon[b]) / 2, (df.lat[a] + df.lat[b]) / 2
        ax.annotate("", xy=(mx + (df.lon[b] - df.lon[a]) * 0.04, my + (df.lat[b] - df.lat[a]) * 0.04),
                    xytext=(mx, my), arrowprops=dict(arrowstyle="-|>", color=OPT, lw=1.2), zorder=3)
    ax.scatter(df.lon, df.lat, s=28, c="#ffffff", edgecolors=OPT, linewidths=1.5, zorder=4)
    ax.scatter([df.lon[start]], [df.lat[start]], s=220, marker="*", c=START,
               edgecolors="#ffffff", zorder=5, label=f"Start/end: {df.state[start]}")
    order = {s: k + 1 for k, s in enumerate(optimized)}
    for i in range(len(df)):
        ax.annotate(f"{df.code[i]} {order[i]}", (df.lon[i], df.lat[i]), xytext=(4, 3),
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.set_title(f"{title}\nOptimized {conv(opt_len):,.1f} {units} vs initial "
                 f"{conv(init_len):,.1f} {units} (great-circle, equirectangular plot)",
                 loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Longitude", color=INK2)
    ax.set_ylabel("Latitude", color=INK2)
    ax.grid(color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_color("#c2c2c2")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def comparison_png(rows, best_km, path, units="mi"):
    """Horizontal bars: tour length per algorithm, with the best-known/optimal line."""
    conv = (lambda x: x) if units == "km" else km_to_miles
    rows = [r for r in rows if r["length_km"] is not None]
    rows = sorted(rows, key=lambda r: r["length_km"], reverse=True)
    labels = [r["algorithm"] for r in rows]
    vals = [conv(r["length_km"]) for r in rows]
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 1.6), dpi=130)
    ys = np.arange(len(vals))
    ax.hlines(ys, conv(best_km), vals, color=OPT, lw=2, zorder=2)  # distance above best
    ax.scatter(vals, ys, s=64, color=OPT, edgecolors="#ffffff", linewidths=2, zorder=3)
    ax.set_yticks(ys, labels)
    ax.axvline(conv(best_km), color=INK, lw=1, ls="--", zorder=1)
    lo = min(vals) * 0.97
    ax.set_xlim(lo, max(vals) * 1.06)
    for y, v, r in zip(range(len(vals)), vals, rows):
        gap = max(0.0, 100 * (r["length_km"] - best_km) / best_km)  # clamp float ties
        ax.text(v, y, f"  {v:,.0f} {units}  (+{gap:.2f}%)", va="center", fontsize=8, color=INK2)
    ax.set_xlabel(f"Tour length ({units}); dashed line = best tour found "
                  f"({conv(best_km):,.1f} {units})", color=INK2)
    ax.set_title("Tour length by algorithm (shorter is better)", loc="left", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
