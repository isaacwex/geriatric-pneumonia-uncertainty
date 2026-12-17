"""
Recount the geriatric cohort directly from the image file names.

Fixes two parser bugs in BaseModelReviewerImprovedCode.ipynb:
  * extract_patient_gender() tested "male" before "female", so every
    CheXpert "Female" file was counted as male.
  * extract_patient_age() took the first <=3-digit number, which for
    ChestX-ray8 names (ChestX-ray8_<n>_<age>_<sex>_...) is not the age.

Usage (Windows example):
  python recount_cohort.py "<dataset root>"
Expects <root>/<Train|Validation|Testing>/<group folder>/**/*.jpg|png
"""
import os, sys, re, glob
from collections import Counter, defaultdict

SPLITS = ["Train", "Validation", "Testing"]

def parse(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    tok = stem.split("_")
    if stem.lower().startswith("chexpert"):
        src = "CheXpert"
        pid = next((t for t in tok if t.lower().startswith("patient")), None)
        i = tok.index(pid) if pid else -1
        age = int(tok[i + 1]) if pid and tok[i + 1].isdigit() else None
        sex = next((t for t in tok if t.lower() in ("male", "female")), "Unknown").capitalize()
    else:
        src = "ChestX-ray8"
        si = next((k for k, t in enumerate(tok) if t.upper() in ("M", "F")), None)
        sex = {"M": "Male", "F": "Female"}[tok[si].upper()] if si is not None else "Unknown"
        age = int(tok[si - 1]) if si is not None and tok[si - 1].isdigit() else None
        pid = next((t for t in tok if t.isdigit() and len(t) == 8), None)
    view = next((t.upper() for t in tok if t.upper() in ("AP", "PA")), "Unknown")
    return src, pid, age, sex, view

def main(root):
    total = Counter(); by = defaultdict(Counter); pats = defaultdict(set)
    ages = []; allpats = set()
    for sp in SPLITS:
        for gdir in sorted(glob.glob(os.path.join(root, sp, "*"))):
            if not os.path.isdir(gdir): continue
            g = os.path.basename(gdir)
            files = [f for ext in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(gdir, "**", "*." + ext), recursive=True)]
            for f in files:
                src, pid, age, sex, view = parse(f)
                total[sp] += 1
                by["group"][(sp, g)] += 1
                by["group_src"][(g, src)] += 1
                by["sex"][sex] += 1
                by["sex_split"][(sp, sex)] += 1
                by["view"][view] += 1
                by["src"][src] += 1
                key = (src, pid)
                pats[sp].add(key); allpats.add(key)
                if age is not None: ages.append(age)
                else: by["age_missing"][src] += 1
    N = sum(total.values())
    print("Images per split:", dict(total), "total", N)
    print("Patients per split:", {k: len(v) for k, v in pats.items()}, "unique", len(allpats))
    overlap = [(a, b, len(pats[a] & pats[b])) for a in SPLITS for b in SPLITS if a < b]
    print("Patient overlap between splits (must be 0):", overlap)
    print("\nImages by split and group:")
    for (sp, g), n in sorted(by["group"].items()): print(f"  {sp:10s} {g:45s} {n:7d}")
    print("\nImages by group and source:")
    for (g, s), n in sorted(by["group_src"].items()): print(f"  {g:45s} {s:12s} {n:7d}")
    print("\nSex (images):")
    for s, n in by["sex"].most_common(): print(f"  {s:8s} {n:7d} ({100*n/N:.2f}%)")
    print("Sex by split:", dict(by["sex_split"]))
    print("\nView:", dict(by["view"]), " Source:", dict(by["src"]))
    if ages:
        print(f"\nAge: min {min(ages)}, max {max(ages)}, n aged exactly 65 = {sum(a == 65 for a in ages)}, "
              f"n < 65 = {sum(a < 65 for a in ages)}; missing: {dict(by['age_missing'])}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
