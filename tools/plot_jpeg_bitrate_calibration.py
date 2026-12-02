"""Export measured JPEG calibration curves from the saved study, without codecs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(study_path, output):
    study = json.loads(study_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    groups = list(study["groups"])
    figure, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4), squeeze=False, sharey=True)
    colors = {"low": "#777777", "medium": "#0072b2", "high": "#d55e00"}
    for ax, key in zip(axes[0], groups):
        group = study["groups"][key]
        measurements = group["measurements"]
        quality = [r["qf"] for r in measurements]
        ax.plot(quality, [r["mean_bpp"] for r in measurements], color="#222222", label="Measured cohort mean")
        ax.fill_between(quality, [r["min_bpp"] for r in measurements], [r["max_bpp"] for r in measurements],
                        color="#999999", alpha=0.2, label="Observed image range")
        for level, selected in study["selections"][key].items():
            ax.axhline(selected["target_bpp"], color=colors[level], linestyle=":", linewidth=1)
            ax.scatter([selected["qf"]], [selected["mean_bpp"]], color=colors[level], s=35, zorder=3)
            offset = (4, -24) if level == "low" else (-110, 12) if selected["qf"] > 65 else (4, 17)
            ax.annotate(f"{level}: QF{selected['qf']}, {selected['mean_bpp']:.3f} bpp",
                        (selected["qf"], selected["mean_bpp"]), xytext=offset,
                        textcoords="offset points", fontsize=8,
                        arrowprops={"arrowstyle": "-", "color": colors[level], "linewidth": 0.7})
        datasets = ", ".join(sorted({c["dataset"] for c in group["cases"]}))
        ax.set(title=f"{datasets}: {group['attack']}\n{len(group['cases'])} cases", xlabel="JPEG quality factor",
               ylabel="Actual DiffJPEG/zlib payload (bpp)", yscale="log", xlim=(0, 105))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="lower right")
    figure.suptitle("Nominal NIC targets: 0.1, 0.4, 1.0 bpp. QF5 is retained even when unmatched.", fontsize=11)
    figure.tight_layout()
    figure.savefig(output / "calibration.png", dpi=180)
    figure.savefig(output / "calibration.pdf")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.study, args.output)
