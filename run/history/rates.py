"""Generate a fully editable vector plot. Coordinates in bp, measurements in m or pp."""

from xml.sax.saxutils import escape

import cairosvg
import numpy as np
import pandas as pd
from paths import REPORTS as out
from paths import ROOT

# The omitted cruise differs by metric. Each point averages windows within seed first.
rates = pd.read_csv(out / "by_rate.csv")
rates = rates[(rates.year == 2014) & (rates.unit == "window")]
records = []
for metric, subset, drop in [
    ("depth_delta", "all", "none"),
    ("depth_delta", "all", "PD19T201"),
    ("area_delta", "all", "none"),
    ("area_delta", "all", "AG_MCMI_22_02"),
    ("area_delta", "initial", "AG_MCMI_22_02"),
]:
    group = rates[(rates.subset == subset) & (rates.omit == drop)]
    for rate in (20, 40, 60, 80):
        data = group[group.rate == f"miss{rate}_real"].sort_values("seed")
        assert list(data.seed) == [1127, 2127, 3127]
        values = data[metric]
        records.append(
            dict(
                metric=metric,
                subset=subset,
                omitted=drop,
                windows=data.windows.iloc[0],
                missing=rate,
                mean=values.mean(),
                min=values.min(),
                max=values.max(),
                **{f"seed{s}": v for s, v in zip(data.seed, values, strict=True)},
            )
        )
pts = pd.DataFrame(records)
pts.to_csv(out / "points.csv", index=False)
masks = {}
for rate in (20, 40, 60, 80):
    with np.load(ROOT / "inputs" / f"2486fceb77d5426a_miss{rate}_real.npz") as source:
        masks[str(rate)] = source["mask"]
        if rate == 20:
            terrain = {"z": source["reference"], "spacing": source["dx"]}
        else:
            assert np.array_equal(source["reference"], terrain["z"])
            assert np.all(source["mask"] <= masks[str(rate - 20)])
ink = "#16334f"
axis = "#415d72"
rule = "#a4c5d1"
grid = "#d4e3eb"
colors = ["#007e91", "#ce8025", "#536e8b"]
labels = ["#006b80", "#a95a0c", "#465f7c"]
parts = []


def add(s):
    parts.append(s)


def group(id):
    add(f'<g id="{id}">')


def end():
    add("</g>")


def txt(x, y, t, size=8, fill=ink, anchor="start", bold=False, italic=False):
    add(
        f'<text x="{x:.4f}" y="{y:.4f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" font-style="{"italic" if italic else "normal"}">{escape(str(t))}</text>'
    )


def rect(x, y, w, h, color, stroke="none", sw=0, r=0):
    add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}" stroke="{stroke}" stroke-width="{sw}"/>'
    )


def line(x, y, u, v, c, w=0.6):
    add(
        f'<line x1="{x:.5f}" y1="{y:.5f}" x2="{u:.5f}" y2="{v:.5f}" stroke="{c}" stroke-width="{w}"/>'
    )


def curve(xy, j, c, width=1.35, label=""):
    val = " ".join(f"{x:.6f},{y:.6f}" for x, y in xy)
    dash = ["none", "4.3 2.3", "1.2 2.5"][j]
    add(
        f'<polyline {label} points="{val}" stroke="{c}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash}" fill="none" stroke-width="{width}"/>'
    )


def mark(x, y, j, c, r=2.3):
    if j == 0:
        add(
            f'<circle cx="{x}" cy="{y}" r="{r + 0.15}" fill="{c}" stroke="white" stroke-width=".6"/>'
        )
    if j == 1:
        rect(x - r + 0.2, y - r + 0.2, 2 * r - 0.4, 2 * r - 0.4, "white", c, 1)
    if j == 2:
        add(
            f'<path d="M{x},{y - r - 0.5}l{r + 0.3},{2 * r + 0.1}h{-2 * r - 0.6}Z" fill="white" stroke="{c}" stroke-width="1"/>'
        )


def header(x, r, letter, title):
    rect(x, 1.8, 10.3, 10.3, ink, r=1.15)
    txt(x + 5.15, 9.8, letter, 8.1, "white", "middle", True)
    txt(x + 14, 9.65, title, 9.3, ink, bold=True)
    line(x, 15, r, 15, rule, 0.45)


# Monotone elevation ramp, with NW illumination of gradients calculated before masking.
stops = np.array(
    [
        [9, 35, 85],
        [13, 74, 149],
        [26, 135, 198],
        [54, 200, 218],
        [124, 225, 209],
        [246, 235, 146],
        [230, 166, 76],
        [174, 87, 38],
    ],
    float,
)


def ramp(t):
    return np.stack([np.interp(t, np.linspace(0, 1, len(stops)), col) for col in stops.T], axis=-1)


def hexcolor(c):
    return "#" + "".join(f"{n:02x}" for n in np.clip(np.round(c), 0, 255).astype(int))


z = terrain["z"].astype(float)
gy, gx = np.gradient(z, float(terrain["spacing"]))
shade = (1 + 2.6 * (gx + gy) / np.sqrt(2)) / np.sqrt(1 + 2.6**2 * (gx**2 + gy**2))
shade = np.clip(1 + 0.48 * (shade - shade.mean()), 0.49, 1.35)
rgb = ramp((z - z.min()) / np.ptp(z)) * shade[..., None]


def gap(x, y, w, h):
    rect(x, y, w, h, "#fbf4e6")
    for u in np.arange(0, w + h, 3.6):
        line(x + max(0, u - h), y + min(h, u), x + min(u, w), y + max(0, u - w), "#dbb47a", 0.32)


def coverage():
    group("survey-coverage")
    header(3, 109, "A", "Survey coverage")
    for idx, k in enumerate(["20", "40", "60", "80"]):
        a = masks[k]
        x = 3 + 54.5 * (idx % 2)
        y = 27.5 + 62 * (idx // 2)
        size = 51.5
        group("mask-" + k)
        rect(x, y - 10.7, size, 10, "#edf4f7", r=0.85)
        txt(x + size / 2, y - 3, k + "% missing", 7.6, ink, "middle", True)
        gap(x, y, size, size)
        add(f'<g transform="translate({x} {y}) scale({size / 128})">')
        # Use one row-run per segment for the clip. A slight overlap inside the clip prevents hairlines.
        d = []
        for i, row in enumerate(a):
            for p, q in np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2):
                d.append(f"M{p} {i}H{q}v1H{p}Z")
        add(
            f'<defs><clipPath id="footprint-{k}"><path id="observed-{k}" d="{"".join(d)}"/></clipPath></defs>'
        )
        add(f'<g id="depth-{k}" clip-path="url(#footprint-{k})" shape-rendering="crispEdges">')
        # Exact cell edges in SVG. Cairo's antialiasing at adjacent cell edges is avoided with an underpaint.
        for passno in range(2):
            group(("underlay-" if not passno else "cells-") + k)
            for i, j in zip(*np.where(a), strict=True):
                c = hexcolor(rgb[i, j])
                if not passno:
                    add(f'<path d="M{j - 0.34} {i - 0.34}h1.68v1.68h-1.68Z" fill="{c}"/>')
                else:
                    add(f'<path d="M{j} {i}h1v1h-1Z" fill="{c}"/>')
            end()
        end()
        end()
        rect(x, y, size, size, "none", "#7891a4", 0.37)
        end()
    add('<defs><linearGradient id="elevation">')
    for j, c in enumerate(stops):
        add(f'<stop offset="{j / (len(stops) - 1)}" stop-color="{hexcolor(c)}"/>')
    add("</linearGradient></defs>")
    rect(3, 144.7, 64.8, 4.2, "url(#elevation)", "#7891a4", 0.29)
    txt(3, 157.1, "−10786", 7.4, axis)
    txt(67.8, 157.1, "−9689 m", 7.4, axis, "end")
    gap(74, 146.5, 9, 7.2)
    rect(74, 146.5, 9, 7.2, "none", "#c39152", 0.42)
    txt(85, 152.8, "Gap", 7.85, ink)
    end()


def panel(i):
    x = 115 + 201 * i
    group("panel-" + "BC"[i])
    header(
        x, x + 196, "BC"[i], ["Depth RMSE difference (m)", "Steep-area error difference (pp)"][i]
    )
    lo, hi = [(-6, 6), (-7, 3)][i]
    left = x + 14
    right = x + 170
    top = 21.5
    bottom = 134.5

    def X(rate):
        return left + 9 + ((rate - 20) / 60) * 141

    def Y(a):
        return top + (hi - a) * (bottom - top) / (hi - lo)

    # Leave small openings in the grid for the labels. Traces and bands remain intact.
    add(f'<defs><clipPath id="grid-{i}">')
    holes = ([(10, 3.88, 69), (10, -3.55, 100)], [(77, -5.8, 69), (20, -2.09, 62), (10, 1.98, 99)])[
        i
    ]
    path = f"M{left} {top}H{right}V{bottom}H{left}Z"
    for off, v, w in holes:
        path += f"M{left + off - 1} {Y(v) - 7}v9h{w}v-9Z"
    add(f'<path d="{path}" clip-rule="evenodd"/></clipPath></defs>')
    add(f'<g clip-path="url(#grid-{i})">')
    for m in [20, 40, 60, 80]:
        line(X(m), top, X(m), bottom, grid, 0.34)
    for n in range(-6, hi + 1, 2):
        if n:
            line(left, Y(n), right, Y(n), grid, 0.36)
    end()
    for m in [20, 40, 60, 80]:
        line(X(m), bottom, X(m), bottom + 2, axis, 0.52)
        txt(X(m), bottom + 9.4, m, 7.7, axis, "middle")
    for n in range(-6, hi + 1, 2):
        y = Y(n)
        if n == 0:
            line(left, y, right, y, "#637f90", 0.7)
        txt(left - 3.5, y + 2.65, str(n).replace("-", "−"), 7.65, axis, "end")
    line(left, top, left, bottom, ink, 0.56)
    line(left, bottom, right, bottom, ink, 0.56)
    txt((left + right) / 2, 156.2, "Missing area (%)", 8.2, ink, "middle")
    tab = pts[pts.metric == ["depth_delta", "area_delta"][i]]
    for j in range(2 + i):
        s = tab.iloc[j * 4 : j * 4 + 4]
        c = colors[j]
        group(f"series-{i}-{j}")

        def xy(name, series=s):
            return list(zip(map(X, series.missing), map(Y, series[name]), strict=True))

        polygon = xy("min") + xy("max")[::-1]
        pos = " ".join(f"{xx:.6f},{yy:.6f}" for xx, yy in polygon)
        add(
            f'<polygon id="envelope-{i}-{j}" points="{pos}" fill="{c}" fill-opacity=".18" stroke="{c}" stroke-opacity=".35" stroke-width=".35"/>'
        )
        curve(xy("mean"), j, c, 1.32, f'id="mean-{i}-{j}"')
        for u, v in xy("mean"):
            mark(u, v, j, c, 2.15)
        val = f"{s['mean'].iloc[-1]:+.2f}".replace("-", "−")
        txt(right + 1, Y(s["mean"].iloc[-1]) + 2.8, val, 8.55, labels[j], bold=True)
        end()
    # Place series names directly on the chart, anchored in open areas near each trace.
    names = [
        [("All 15 windows", 11, 3.88), ("Without PD19T201 (11)", 11, -3.55)],
        [
            ("All 15 windows", 78, -5.8),
            ("Excl. AG (13)", 21, -2.09),
            ("Original without AG (7)", 11, 1.98),
        ],
    ][i]
    for j, (name, dx, v) in enumerate(names):
        xx = left + dx
        yy = Y(v)
        curve([(xx, yy - 2.5), (xx + 12, yy - 2.5)], j, colors[j], 1.12)
        mark(xx + 6, yy - 2.5, j, colors[j], 1.87)
        txt(xx + 15, yy, name, 7.85, labels[j], bold=True)
    end()


add(
    '<svg xmlns="http://www.w3.org/2000/svg" width="516pt" height="159pt" viewBox="0 0 516 159" font-family="Nimbus Roman">'
)
add(
    "<title>Historical bathymetry update under nested masks</title><desc>Observed shaded elevations in PD19TT02. Flow minus matched regression by missing fraction. Bands span three paired training seeds.</desc>"
)
rect(0, 0, 516, 159, "white")
coverage()
for x in [112, 313.5]:
    line(x, 17.5, x, 157, "#c5dbe4", 0.42)
for i in range(2):
    panel(i)
add("</svg>")
file = out / "historical_rates.svg"
file.write_text("\n".join(parts) + "\n")
cairosvg.svg2pdf(url=str(file), write_to=str(file.with_suffix(".pdf")))
