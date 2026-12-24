"""Download the public PhysioNet treadmill dataset (992 maximal tests, HR + breath-by-breath VO2, ages 10-63) into
data/public/treadmill-exercise-cardioresp/ .

    python tools/fetch_public_data.py

Open-access dataset, please cite:  Mongin D, Garcia Romero J, Alvero Cruz JR. Treadmill Maximal Exercise Tests from the
Exercise Physiology and Human Performance Lab of the University of Malaga (v1.0.1). PhysioNet, 2021. doi:10.13026/DE8X-QG95
Page (read the license + the column/sex-code description there):  https://physionet.org/content/treadmill-exercise-cardioresp/1.0.1/

If this script cannot reach the site (firewall), download   subject-info.csv   and   test_measure.csv   from that page in a
browser and put both files into  data/public/treadmill-exercise-cardioresp/
Then:   python main.py wide-train --public-dir data/public/treadmill-exercise-cardioresp --public-sex1-is <male|female>
"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files/treadmill-exercise-cardioresp/1.0.1/"
FILES = ["subject-info.csv", "test_measure.csv"]
DEST = Path(__file__).resolve().parents[1] / "data" / "public" / "treadmill-exercise-cardioresp"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        out = DEST / f
        if out.exists() and out.stat().st_size > 0:
            print(f"already there: {out}")
            continue
        print(f"downloading {BASE + f} ...")
        try:
            urllib.request.urlretrieve(BASE + f, out)
        except Exception as e:
            sys.exit(f"download failed ({e}).\nDownload the two files manually from "
                     f"https://physionet.org/content/treadmill-exercise-cardioresp/1.0.1/ into {DEST}")
        print(f"  saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    import pandas as pd
    si = pd.read_csv(DEST / "subject-info.csv", nrows=5)
    print("\nsubject-info.csv columns:", list(si.columns))
    full = pd.read_csv(DEST / "subject-info.csv")
    for c in full.columns:
        if str(c).lower() in ("sex", "gender"):
            print(f"value counts of '{c}': {full[c].value_counts().to_dict()}   <- check on the PhysioNet page what code 1 means")
    print("test_measure.csv columns:", list(pd.read_csv(DEST / "test_measure.csv", nrows=2).columns))


if __name__ == "__main__":
    main()
