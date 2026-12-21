"""Run as python -B -m scripts.n38_v15_draw from this bundle's root."""

import argparse, os, runpy
from pathlib import Path

root = Path(__file__).resolve().parents[1]
from scripts.locations import DATA

default = DATA / "figure_data"
old = {
    "1": "fig1",
    "2": "fig2",
    "3": "fig3",
    "4": "fig4",
    "S1": "paired_hits",
    "S2": "figS1",
    "S3": "figS2",
    "S4": "figS3",
}
new = {"5": "history", "6": "pareto", "S6": "curvature"}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plates", nargs="*")
    ap.add_argument("--data", type=Path, default=default)
    ap.add_argument("--out", type=Path, default=root / "outputs" / "figures")
    args = ap.parse_args()
    os.environ["N38_V15_DATA"] = str(args.data.resolve())
    os.environ["N38_V15_OUT"] = str(args.out.resolve())
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib.font_manager import findfont

    findfont("Arial", fallback_to_default=False)
    for name in dict.fromkeys({"S5": "5", "S7": "6"}.get(k, k) for k in (args.plates or [*old, *new])):
        if name in old:
            runpy.run_module("scripts.n38_v15_" + old[name], run_name="__main__")
        elif name in new:
            from scripts import n38_v15_new as art

            # Reset math symbols and key spacing explicitly when 05/09 plots ran first.
            with (
                art.journal_style("Arial"),
                mpl.rc_context(
                    {
                        "hatch.linewidth": 0.47,
                        "mathtext.default": "normal",
                        "legend.borderaxespad": 0.5,
                        "legend.handlelength": 2.0,
                        "legend.labelspacing": 0.5,
                    }
                ),
            ):
                getattr(art, new[name])()
        else:
            ap.error("Unknown plate " + name)
