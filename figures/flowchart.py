"""Draw the graceful selector's per-hour decision path (thesis Figure 4.1).

Writes thesis_New/figures/graceful_flowchart.{pdf,png}. Compact layout: one
main column with short boxes, the sleep exit in a side column.

    python graph/make_graceful_flowchart.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

OUT_DIR = Path(__file__).resolve().parent / "out"

# Palette (matches the earlier figure)
GREEN = ("#e9eee6", "#5a7552")
GREY = ("#f4f4f2", "#444444")
GOLD = ("#fdf6e3", "#8a7020")
BLUE = ("#e8edf4", "#3a6699")
RED = ("#f6e6e4", "#a5524a")
ARROW = "#444444"

W = 6.6                      # figure width, inches
X0, X1 = 0.08, 5.2           # main column
CX = (X0 + X1) / 2
SLEEP_X0, SLEEP_X1 = 5.55, 6.55
BUS_X = (SLEEP_X0 + SLEEP_X1) / 2
FS = 9                       # base font size
GAP = 0.17


def box(ax, x0, y_top, w, h, text, colors, fs=FS, bold=False):
    fill, edge = colors
    ax.add_patch(FancyBboxPatch(
        (x0, y_top - h), w, h, boxstyle="round,pad=0,rounding_size=0.05",
        facecolor=fill, edgecolor=edge, linewidth=1.1))
    ax.text(x0 + w / 2, y_top - h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)
    return y_top - h


def arrow(ax, x0, y0, x1, y1, color=ARROW):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                mutation_scale=9, shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color=ARROW):
    ax.plot(xs, ys, color=color, lw=1.1, solid_capstyle="butt")


def main():
    H = 5.65
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    y = H - 0.06
    y = box(ax, X0, y, X1 - X0, 0.32,
            "Start of hour: state of charge, hour of day, "
            "current irradiance, 24 h forecast", GREEN, fs=FS - 0.5, bold=True)

    # Four normalized inputs
    inputs = [r"$h_{soc}$" "\ncharge above\nthe floor",
              r"$h_{sun}$" "\ndaylight hours\nremaining",
              r"$h_{now}$" "\ncurrent\nirradiance",
              r"$h_{fcst}$" "\nforecast supply\nvs. demand"]
    n, sep = len(inputs), 0.09
    iw = (X1 - X0 - (n - 1) * sep) / n
    in_top = y - GAP
    centers = []
    for i, label in enumerate(inputs):
        x = X0 + i * (iw + sep)
        centers.append(x + iw / 2)
        arrow(ax, x + iw / 2, y, x + iw / 2, in_top)
        in_bot = box(ax, x, in_top, iw, 0.62, label, GREY, fs=FS - 0.5)

    # Merge the inputs into the score
    bus_y = in_bot - 0.09
    for c in centers:
        line(ax, [c, c], [in_bot, bus_y])
    line(ax, [centers[0], centers[-1]], [bus_y, bus_y])
    y = bus_y - 0.15
    arrow(ax, CX, bus_y, CX, y)

    y = box(ax, X0, y, X1 - X0, 0.32,
            r"Energy-availability score  $H=\Sigma_i\, w_i h_i$,  "
            r"clipped to $[0,1]$", GREY)
    arrow(ax, CX, y, CX, y - GAP)
    y = box(ax, X0, y - GAP, X1 - X0, 0.32,
            r"Smooth over time:  "
            r"$H_{ema}=\alpha H+(1-\alpha)\,H_{ema}^{prev}$", GREY)

    # Sleep decision
    dh, dw = 0.46, 2.1
    d_top = y - GAP
    arrow(ax, CX, y, CX, d_top)
    d_mid = d_top - dh / 2
    ax.add_patch(Polygon(
        [(CX, d_top), (CX + dw / 2, d_mid), (CX, d_top - dh),
         (CX - dw / 2, d_mid)],
        closed=True, facecolor=GOLD[0], edgecolor=GOLD[1], linewidth=1.1))
    ax.text(CX, d_mid, r"$H_{ema} < 0.10$ ?", ha="center", va="center",
            fontsize=FS)

    sleep_h = 0.34
    box(ax, SLEEP_X0, d_mid + sleep_h / 2, SLEEP_X1 - SLEEP_X0, sleep_h,
        "Sleep", RED, bold=True)
    arrow(ax, CX + dw / 2, d_mid, SLEEP_X0, d_mid, color=RED[1])
    ax.text((CX + dw / 2 + SLEEP_X0) / 2, d_mid + 0.06, "yes",
            ha="center", va="bottom", fontsize=FS - 1, color="#555555")

    y = d_top - dh
    map_top = y - 0.2
    arrow(ax, CX, y, CX, map_top)
    ax.text(CX + 0.08, y - 0.1, "no", ha="left", va="center",
            fontsize=FS - 1, color="#555555")
    y = box(ax, X0, map_top, X1 - X0, 0.32,
            r"Map $H_{ema}$ to a model tier  (higher score $\rightarrow$ "
            r"larger model)", GREY)

    # Constraints, applied in order
    constraints = [
        r"Descent cap:  limit how far accuracy can drop in one step;"
        "\nupward steps are unrestricted",
        "Overnight look-ahead ceiling:  no limit by day; after sunset,"
        "\nkeep only tiers that last until sunrise",
        "Feasibility gate:  step down until this hour's drain fits"
        "\nthe charge above the floor",
    ]
    mids = []
    for text in constraints:
        top = y - GAP
        arrow(ax, CX, y, CX, top)
        y = box(ax, X0, top, X1 - X0, 0.42, text, BLUE, fs=FS - 0.5)
        mids.append(top - 0.21)

    # Ceiling and gate exit to sleep when no tier survives
    for m in mids[1:]:
        line(ax, [X1, BUS_X], [m, m], color=RED[1])
    arrow(ax, BUS_X, mids[-1], BUS_X, d_mid - sleep_h / 2, color=RED[1])
    ax.text(BUS_X + 0.07, (mids[1] + mids[2]) / 2, "no tier\nsurvives",
            ha="left", va="center", fontsize=FS - 1, color=RED[1])

    run_w = 2.4
    run_top = y - GAP
    arrow(ax, CX, y, CX, run_top)
    y = box(ax, CX - run_w / 2, run_top, run_w, 0.32, "Run selected model",
            GREEN, bold=True)
    assert y > 0, f"figure too short by {-y:.2f} in"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"graceful_flowchart.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {OUT_DIR}/graceful_flowchart.{{pdf,png}}")


if __name__ == "__main__":
    main()
