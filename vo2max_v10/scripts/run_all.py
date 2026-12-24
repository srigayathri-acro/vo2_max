"""Whole pipeline: audit -> athlete table -> LOAO validation -> model selection -> final fit -> output/results.md

    python scripts/run_all.py                       # data in data/dataset
    python scripts/run_all.py --data-dir "D:/my/dataset"
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vo2 import models as M
from vo2.config import load_config
from vo2.dataset import build_dataset
from vo2.final import fit_final, save_model
from vo2.report import write_results
from vo2.validate import loao, ramp_threshold_sensitivity, select_best, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config, a.data_dir)
    out = cfg["_output_dir"]
    out.mkdir(parents=True, exist_ok=True)

    table, wins, audit = build_dataset(cfg)
    table.to_csv(out / "athlete_table.csv", index=False)
    audit.to_csv(out / "data_audit.csv", index=False)
    print(audit.to_string(index=False))

    cands = M.default_candidates()
    long = loao(table, cands, cfg)
    long.to_csv(out / "loao_predictions.csv", index=False)
    summ = summary(long, cfg)
    summ.to_csv(out / "loao_summary.csv", index=False)
    sel = select_best(long, table, cands, bool(cfg["use_anthropometrics"]))
    sens = ramp_threshold_sensitivity(wins, table, cfg)
    model = fit_final(table, cands, sel, long, cfg)
    save_model(model, cfg["_models_dir"] / "vo2max_model.json")

    # resubstitution (training fit) - reported ONLY to show how misleading it is
    byname = {c.name: c for c in cands}
    resub = []
    for _, r in table.iterrows():
        s = sel[r["session_type"]]
        c = byname[s["candidate"]]
        p = M.fit(c, M.training_set(c, table, r["session_type"]), r["session_type"], cfg["model"]["ridge_alphas"])
        resub.append(M.predict(p, r) - r["vo2max"])
    table["resub_err"] = resub

    # plot: LOAO prediction vs CPET VO2max
    fig, ax = plt.subplots(figsize=(6.4, 6))
    lim = [table["vo2max"].min() - 6, table["vo2max"].max() + 6]
    ax.plot(lim, lim, "k-", lw=1)
    ax.fill_between(lim, [lim[0] - 2, lim[1] - 2], [lim[0] + 2, lim[1] + 2], color="green", alpha=.15, label="+-2 target")
    for st, mk in (("free_training", "o"), ("ramp_test", "s")):
        for cand, col, lab in (("mean_all", "grey", "global mean"),):
            g = long[(long.candidate == cand) & (long.session_type == st)]
            ax.scatter(g.y, g.pred, marker=mk, c=col, alpha=.6, label=f"{lab} ({st})")
        g = pd.concat([long[(long.candidate == sel[st]["candidate"]) & (long.session_type == st)]])
        ax.scatter(g.y, g.pred, marker=mk, c="tab:red", s=60, label=f"selected: {sel[st]['candidate']} ({st})")
        for _, r in g.iterrows():
            ax.annotate(r.athlete.split()[0], (r.y, r.pred), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("CPET VO2max (mL/kg/min)"); ax.set_ylabel("Leave-one-athlete-out prediction")
    ax.legend(fontsize=6, loc="upper left"); ax.set_title("Honest (LOAO) accuracy")
    fig.tight_layout(); fig.savefig(out / "loao_pred_vs_actual.png", dpi=140); plt.close(fig)

    write_results(out / "results.md", cfg, table, audit, long, summ, sel, sens)
    print("\nSelected per session type:", {k: (v["candidate"], round(v["loao_mae"], 2)) for k, v in sel.items()})
    print("Wrote", out / "results.md", "and", cfg["_models_dir"] / "vo2max_model.json")


if __name__ == "__main__":
    main()
