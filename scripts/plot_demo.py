"""Render a four-panel overview from a synthetic softparent demo archive."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("output")
    args = parser.parse_args()
    with np.load(args.archive) as data:
        fields = [data["coarse"], data["fine"], data["mean"], data["raw_p95"] - data["raw_p05"]]
    terrain = LinearSegmentedColormap.from_list(
        "elevation", ["#10264d", "#215387", "#14859c", "#39b3a5", "#b5e3bf", "#ffe5a4"]
    )
    terrain.set_bad("#e6edf2")
    spread = LinearSegmentedColormap.from_list(
        "width", ["#f1f5f8", "#fed789", "#db7547", "#97305b", "#412349"]
    )
    fig = plt.figure(figsize=(12, 3.75), facecolor="#ffffff")
    names = ["Coarse grid", "Soundings", "Ensemble mean", "Raw 90% span"]
    high = np.ceil(fields[-1].max() / 5) * 5
    for i, (field, name) in enumerate(zip(fields, names, strict=True)):
        ax = fig.add_axes([0.022 + i * 0.246, 0.157, 0.218, 0.697])
        artist = ax.imshow(
            field,
            interpolation="nearest",
            cmap=terrain if i < 3 else spread,
            vmin=-1940 if i < 3 else 0,
            vmax=-1640 if i < 3 else high,
        )
        ax.set_title(name, loc="left", fontsize=13, color="#19354d", fontweight="bold", pad=10)
        ax.axis("off")
        if i in [2, 3]:
            axis = fig.add_axes(
                [0.022 if i == 2 else 0.76, 0.096, 0.71 if i == 2 else 0.218, 0.022]
            )
            bar = fig.colorbar(
                artist,
                cax=axis,
                orientation="horizontal",
                ticks=np.linspace(-1940, -1640, 7) if i == 2 else [0, high / 2, high],
            )
            bar.ax.tick_params(length=0, pad=4, labelsize=10, colors="#415d72")
            bar.ax.get_xticklabels()[0].set_ha("left")
            bar.ax.get_xticklabels()[-1].set_ha("right")
            bar.outline.set_visible(False)
    fig.savefig(args.output, dpi=165)


if __name__ == "__main__":
    main()
