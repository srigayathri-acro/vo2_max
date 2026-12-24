"""SPRINT model.  To add another sport copy this folder, rename it, change `sport`, the folder names and aliases,
and add one import line in sports/__init__.py.  Override any BaseSportModel method only if the sport needs it."""
from core.base_model import BaseSportModel
from core.registry import register


@register
class SprintModel(BaseSportModel):
    sport = "sprint"
    train_dirs = ["cpet_train"]          # data/sprint/cpet_train/       lab CPET .xlsx/.xlsm  (TRAIN + VALIDATE)
    test_dirs = ["holdout_400m"]         # data/sprint/holdout_400m/     lab CPET files never used for fitting (TEST)
    wearable_dir = "wearable"            # data/sprint/wearable/<Athlete>/  RMS + HR zips
    labels_file = "labels.csv"           # data/sprint/labels.csv        VO2max of the wearable athletes
    paired_dir = "paired"                # data/sprint/paired/*.csv      optional HR+RMS+VO2 recorded together

    # same person written differently in the lab file and the wearable folder
    person_aliases = {
        "Vignesh M": "Vignesh V", "Gokul V": "Gokul Krishna", "Ajay": "Ajay D", "Sarabeshwar": "Sarabeshwar L",
    }
