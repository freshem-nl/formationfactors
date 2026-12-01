"""Figure of the FF / ECs groups of two runs, one above the other: the current grouping and the test-based one.

Reads the statistics outputs of each run (not the hard-coded rules of ff_ecs_groups.py), so it shows what the look-up
table actually uses:
  1) stratigraphy groups (special_stats of look_up_table_monte_carlo.py, statistics from
     median_mean_std_stratlitho_manual_groups.csv)
  2) facies groups (lithofacies_for_monte_carlo.csv)
  3) facies without a group of their own -> lithoclass statistics (litho_for_monte_carlo.csv)
Each box gives n, the median F and the median ECs (exp of the ln mean). Boxes of the lower panel that are new or
changed against the upper panel have a dark edge.

Run from the repository root:
    python src/5-visualize/plot_grouping_comparison.py [--out reports/lab_table_comparison/fig_grouping.png]
"""
import argparse
import io
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
import plot_ff_ecs_groups as pg  # noqa: E402
from ff_ecs_groups import FACIES_OF  # noqa: E402
from style_colors import FACIES_COLOR, FACIES_TEXT  # noqa: E402

# keep in sync with special_stats in look_up_table_monte_carlo.py
SPECIAL_V4 = [("v", "NIHO"), ("v", "NIBA"), ("kz", "EC"), ("kz", "WA"), ("kz", "NAWA+NAWO"), ("kz", "BX+DRGI")]
SPECIAL_TESTS = [("v", "NIHO"), ("v", "NIBA"), ("k", "NAWA"), ("k", "NAWO"), ("kz", "EC"), ("kz", "WA"),
                 ("kz", "DRGI"), ("kz", "NAWO"), ("zf", "NAWO"), ("zm", "NASC"), ("zm", "URVE"), ("zm", "NAZA"),
                 ("zg", "PZ"), ("zg", "URVE")]
RUNS = {
    "v5n": ("data/4-output/ff_ecs_uncertainty_20261113_nofloor", SPECIAL_V4,
            "Current grouping (v5n): v4 groups, disturbed samples only"),
    "v5g": ("data/4-output/ff_ecs_uncertainty_20261113_tests", SPECIAL_TESTS,
            "Test-based grouping (v5g): disturbed + unpaired in-situ samples, Kruskal–Wallis / Dunn, α = 0.1"),
}
# units without a GeoTOP or REGIS code starting with them: the group exists but no look-up row uses it
UNUSED = {"URVE"}
FS_VAL = 7


def caption(n, mf, me):
    return f"n = {int(n)} · F {np.exp(mf):.2f} · ECs {np.exp(me):.3f}"


def rows_of(out_root, special):
    d = Path(out_root) / "SIP3_SIP5_combined"
    fac = pd.read_csv(d / "for_monte_carlo/lithofacies_for_monte_carlo.csv")
    lit = pd.read_csv(d / "for_monte_carlo/litho_for_monte_carlo.csv").set_index("LITHOKLASSE_CD")
    stl = pd.read_csv(d / "dunn_test_results_lithostrat/median_mean_std_stratlitho_manual_groups.csv")
    rows = {}
    for litho, _ in pg.LITHO_ROWS:
        c1 = []
        for l_, grp in special:
            if l_ != litho:
                continue
            r = stl[(stl.LITHOKLASSE_CD == l_) & (stl.strat_group == grp)].iloc[0]
            chips = [(m, FACIES_OF.get(m, "marien")) for m in grp.split("+")]
            c1.append((chips, caption(r.n, r.mean_log_ff, r.mean_log_surfcond), grp in UNUSED))
        fg = fac[fac.LITHOKLASSE_CD == litho]
        c2 = [([(m, m) for m in r.facies_group.split("+")], caption(r.n, r.mean_log_ff, r.mean_log_surfcond), False)
              for r in fg.itertuples()]
        used = {m for g in fg.facies_group for m in g.split("+")}
        rest = [f for f in pg.FACIES_ORDER if f not in used]
        r = lit.loc[litho]
        c3 = [([(f, f) for f in rest], "lithoclass: " + caption(r.n, r.mean_log_ff, r.mean_log_surfcond), False)]
        rows[litho] = (c1, c2, c3)
    return rows


def draw(rows, title, compare=None):
    def bw(chips, cap):
        return pg.box_w(chips, cap)

    heads = ["1  Stratigraphy groups", "2  Facies groups", "3  Other facies → lithoclass"]
    names = dict(pg.LITHO_ROWS)
    label_w = max(max(pg.tw(names[l], pg.FS_NAME) for l in rows), max(pg.tw(l, pg.FS_CODE, True) for l in rows))

    def cw(cells):
        return sum(bw(c[0], c[1]) for c in cells) + pg.BOX_GAP * max(len(cells) - 1, 0)
    col_w = [max(max(cw(rows[l][i]) for l in rows), pg.tw(heads[i], pg.FS_HEAD, True)) for i in range(3)]
    x0 = 4
    xs = [x0 + label_w + pg.COL_GAP]
    for w in col_w[:-1]:
        xs.append(xs[-1] + w + pg.COL_GAP)
    width = xs[-1] + col_w[-1] + 8
    title_h, head_h = 24, 24
    height = title_h + head_h + len(rows) * pg.ROW_H + 6
    fig = plt.figure(figsize=(width / 72, height / 72))
    fig.patch.set_facecolor(pg.SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    ax.text(x0, height - 4, title, fontsize=11, fontproperties=pg.FONT_B, color=pg.INK, va="top")
    for x, h in zip(xs, heads):
        ax.text(x, height - title_h - 2, h, fontsize=pg.FS_HEAD, fontproperties=pg.FONT_B, color=pg.INK2, va="top")
    old = {}
    if compare:
        for l_, cols in compare.items():
            for i, cells in enumerate(cols):
                for chips, cap, _ in cells:
                    old[(l_, i, tuple(c[0] for c in chips))] = cap
    yc = height - title_h - head_h - pg.ROW_H / 2
    for litho, cols in rows.items():
        ax.text(x0, yc + pg.BOX_H / 2, litho, fontsize=pg.FS_CODE, fontproperties=pg.FONT_B, color=pg.INK, va="top")
        ax.text(x0, yc + pg.BOX_H / 2 - 16, names[litho], fontsize=pg.FS_NAME, color=pg.INK2, va="top",
                fontproperties=pg.FONT, linespacing=1.1)
        for i, (x, cells) in enumerate(zip(xs, cols)):
            if not cells:
                ax.text(x + 2, yc, "–", color=pg.MUTED, va="center", fontsize=pg.FS_CHIP)
            for chips, cap, unused in cells:
                w = pg.draw_box(ax, x, yc, chips, cap, dashed=(i == 2) or unused)
                k = (litho, i, tuple(c[0] for c in chips))
                if compare is not None and old.get(k) != cap:
                    new = k not in old
                    ax.add_patch(FancyBboxPatch((x, yc - pg.BOX_H / 2), w, pg.BOX_H,
                                                boxstyle="round,pad=0,rounding_size=4", fc="none",
                                                ec=pg.INK if new else "#7a7974", lw=1.8 if new else 1.0,
                                                ls=(0, (3, 2)) if unused or i == 2 else "-"))
                x += w + pg.BOX_GAP
        ax.plot([x0, width - 8], [yc - pg.ROW_H / 2, yc - pg.ROW_H / 2], color=pg.RULE, lw=0.8)
        yc -= pg.ROW_H
    buf = io.BytesIO()
    fig.savefig(buf, dpi=200, facecolor=pg.SURFACE)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def legend_img(width_px):
    fig = plt.figure(figsize=(width_px / 200, 0.55))
    fig.patch.set_facecolor(pg.SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    h = [Patch(fc=FACIES_COLOR[f], ec="none", label=f) for f in pg.FACIES_ORDER]
    ax.legend(handles=h, loc="center left", ncol=5, frameon=False, fontsize=8.5, handlelength=1.2,
              bbox_to_anchor=(0.005, 0.5))
    ax.text(0.995, 0.5, "One box = one lognormal distribution; several chips = merged. Column 1 overrides 2, 2 overrides "
            "3.\nLower panel: thick dark edge = new group, thin edge = same group, other statistics; dashed column 1 "
            "box = no GeoTOP/REGIS unit uses it.", transform=ax.transAxes, ha="right", va="center", fontsize=7,
            color=pg.INK2)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=200, facecolor=pg.SURFACE)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main(out):
    a = rows_of(*RUNS["v5n"][:2])
    b = rows_of(*RUNS["v5g"][:2])
    ia = draw(a, RUNS["v5n"][2])
    ib = draw(b, RUNS["v5g"][2], compare=a)
    w = max(ia.width, ib.width)
    lg = legend_img(w)
    img = Image.new("RGB", (w, ia.height + ib.height + lg.height), (252, 252, 251))
    img.paste(ia, (0, 0))
    img.paste(ib, (0, ia.height))
    img.paste(lg, (0, ia.height + ib.height))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[2])
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("reports/lab_table_comparison/fig_grouping_v5n_v5g.png"))
    main(p.parse_args().out)
