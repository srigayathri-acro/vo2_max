"""Fitness class 1-7 from Shvartz & Reibold (1990), exactly as printed in Table 1 of the Polar white paper.
Upper bounds of classes 1..6 (class 7 = above the last bound)."""
MEN = {(20, 24): (32, 38, 44, 51, 57, 62), (25, 29): (31, 36, 43, 49, 54, 59), (30, 34): (29, 35, 41, 46, 52, 56),
       (35, 39): (28, 33, 39, 44, 49, 54), (40, 44): (26, 32, 36, 42, 47, 51), (45, 49): (25, 30, 35, 40, 44, 48),
       (50, 54): (24, 28, 33, 37, 42, 46), (55, 59): (22, 27, 31, 35, 40, 43), (60, 65): (21, 25, 29, 33, 37, 40)}
WOMEN = {(20, 24): (27, 32, 37, 42, 47, 51), (25, 29): (26, 31, 36, 41, 45, 49), (30, 34): (25, 30, 34, 38, 43, 46),
         (35, 39): (24, 28, 32, 36, 41, 44), (40, 44): (22, 26, 30, 34, 38, 41), (45, 49): (21, 24, 28, 32, 36, 38),
         (50, 54): (19, 23, 26, 30, 33, 36), (55, 59): (18, 21, 24, 28, 31, 33), (60, 65): (16, 19, 22, 25, 28, 30)}
LABELS = {1: "very poor", 2: "poor", 3: "fair", 4: "average", 5: "good", 6: "very good", 7: "excellent"}


def fitness_class(vo2max: float, age: float, sex: str) -> int:
    """Class 1..7. Table covers ages 20-65; ages outside are clamped to the nearest band."""
    tbl = MEN if str(sex).upper().startswith("M") else WOMEN
    a = min(max(int(age), 20), 65)
    bounds = next(v for (lo, hi), v in tbl.items() if lo <= a <= hi)
    # '<32' = class 1, '32-37' = class 2 ... '>62' = class 7
    return 1 + sum(vo2max >= b for b in bounds)
