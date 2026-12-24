"""Build dataset -> LOAO benchmark of every model -> train + save the selected one.   python scripts/run_all.py --data-dir <folder with WEARABLE/ and CPET/>"""
from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from vo2.config import load_config
from vo2.dataset import build_dataset
from vo2.final import pick_final, run_benchmark, save_model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir"); ap.add_argument("--config")
    ap.add_argument("--no-nested", action="store_true", help="skip the (slower) nested equation search benchmark")
    ap.add_argument("--hr-rms-only", action="store_true", help="forbid age/weight/height/sex inputs (HR + RMS only)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(a.config, a.data_dir)
    out, mdl = cfg["_output_dir"], cfg["_models_dir"]; out.mkdir(exist_ok=True, parents=True)
    table, wins, aud = build_dataset(cfg)
    table.to_csv(out / "athlete_table.csv", index=False); aud.to_csv(out / "data_audit.csv", index=False)
    print(f"{len(table)} athletes built.\n"); print(aud[["athlete", "session_type", "hours_used", "vo2max_results_sheet", "rer_peak", "flags"]].to_string(index=False))
    summ, preds, cands = run_benchmark(table, cfg, nested=not a.no_nested, use_anthro=not a.hr_rms_only)
    summ.to_csv(out / "loao_summary.csv", index=False)
    pd.concat([r.assign(model=k) for k, r in preds.items()]).to_csv(out / "loao_predictions.csv", index=False)
    final = pick_final(summ, cands)
    meta = save_model(cands[final], table, preds[final], cfg, mdl / "vo2max_model.pkl")
    pd.set_option("display.width", 220)
    print("\nLOAO results (every number = unseen athlete):"); print(summ.round(3).to_string(index=False))
    print(f"\nSelected: {final}\n  {meta['equation']}\n  LOAO MAE {meta['loao_mae']:.2f}; 80% of unseen-athlete errors within +-{meta['interval_halfwidth']:.1f} mL/kg/min")
    r = preds[final]
    fig, ax = plt.subplots(figsize=(6, 6))
    for g, c in (("free_training", "tab:blue"), ("ramp_test", "tab:red")):
        x = r[r.session_type == g]; ax.scatter(x.actual, x.pred, c=c, label=g)
    for _, x in r.iterrows(): ax.annotate(x.athlete.split()[0], (x.actual, x.pred), fontsize=7)
    lo, hi = r.actual.min() - 3, r.actual.max() + 3
    ax.plot([lo, hi], [lo, hi], "k-"); ax.fill_between([lo, hi], [lo - 2, hi - 2], [lo + 2, hi + 2], alpha=.15, color="green", label="+-2")
    ax.set_xlabel("CPET VO2max"); ax.set_ylabel("Predicted (athlete held out)"); ax.set_title(f"LOAO - {final}"); ax.legend()
    fig.savefig(out / "loao_pred_vs_actual.png", dpi=130, bbox_inches="tight")
    r.assign(abs_err=r.err.abs()).round(2).to_csv(out / "loao_selected_per_athlete.csv", index=False)
    print("\n", r.round(1).to_string(index=False))

if __name__ == "__main__":
    main()
