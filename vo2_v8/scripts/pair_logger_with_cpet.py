"""Find wearable-logger sessions that were recorded DURING a lab test (same HR trace), align them and save
logger-HR + lab-VO2 pairs to data/paired/.  Re-run whenever you add athletes / tests.

  python scripts/pair_logger_with_cpet.py            # scans data/test/athletes/*
A pair is accepted when the aligned HR traces correlate >= 0.95 over >= 10 min.
TO GET MORE PAIRS: wear the logger during every lab test (and note the clock time) - they are picked up automatically.
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.cpet_loader import find_cpet_files, load_test
from src.wearable import match_cpet, iter_sessions, to_segments


def best_lag(a, b, min_overlap=600):
    za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std(); best = (-1, 0, 0)
    for stage, rng_ in (("coarse", range(-len(zb) + min_overlap, len(za) - min_overlap, 3)), ("fine", None)):
        if stage == "fine":
            rng_ = range(best[1] - 3, best[1] + 4)
        for lag in rng_:
            i0, j0 = max(0, lag), max(0, -lag); m = min(len(za) - i0, len(zb) - j0)
            if m < min_overlap: continue
            c = np.corrcoef(za[i0:i0 + m], zb[j0:j0 + m])[0, 1]
            if c > best[0]: best = (c, lag, m)
    return best


def main():
    C.PAIRED_DIR.mkdir(exist_ok=True, parents=True)
    cpets = find_cpet_files(C.TRAIN_DIRS + [C.HOLDOUT_DIR]); rep = []
    for adir in sorted(p for p in C.WEARABLE_DIR.iterdir() if p.is_dir()):
        for h in match_cpet(adir.name, cpets):
            m = re.search(r"(20\d{6})", h.name)
            if not m: continue
            day = pd.Timestamp(m.group(1), tz="UTC"); L = load_test(h); cp = L["df"]; cart = cp["hr"].values
            for sname, df in iter_sessions(adir):
                if not (day - pd.Timedelta(days=1) < df.timestamp.iloc[0] < day + pd.Timedelta(days=2)): continue
                for t0, hr in to_segments(df):
                    if len(hr) < 600: continue
                    c, lag, m_ = best_lag(cart, hr)
                    ok = c >= 0.95 and m_ >= 600
                    if ok:
                        j = np.arange(len(cart)) - lag                      # logger index for each lab second
                        v = (j >= 0) & (j < len(hr))
                        out = cp.loc[v, ["t", "vo2", "vo2_raw", "phase", "hr"]].rename(columns={"hr": "cart_hr"}).copy()
                        out["logger_hr"] = hr[j[v]]
                        out.to_csv(C.PAIRED_DIR / f"{adir.name}__{h.stem[:30]}.csv", index=False)
                        rep.append(dict(athlete=adir.name, cpet=h.name, session=sname, corr=c, lag_s=lag, overlap_s=m_,
                                        hr_mae_bpm=float(np.abs(out.logger_hr - out.cart_hr).mean()), hr_diff_sd=float((out.logger_hr - out.cart_hr).std())))
                    print(f"{adir.name:16s} {h.name[:28]:28s} session {sname[-22:]} corr={c:.2f} {'-> PAIRED' if ok else ''}")
    R = pd.DataFrame(rep); R.to_csv(C.OUT_DIR / "paired_sessions.csv", index=False); print(R.round(2).to_string() if len(R) else "no paired sessions found")


if __name__ == "__main__":
    main()
