"""
CheXpert file-name collision check (Reviewer 4, comment 4.1).

When the geriatric CheXpert subset was exported, each image was saved into the
folder of its label group under a name built from
    CheXpert_<patient>_<age>_<Sex>_<AP|PA>_view<k>_frontal
The study number is not part of the name, so two studies of the same patient,
at the same age, with the same projection, view number and label group, were
written to the same path and the later one overwrote the earlier one.

This script rebuilds the export from the CheXpert label file(s) and reports:
  1. how many labelled images map to how many unique files (does it reproduce 45,848?)
  2. patient coverage: patients and (patient, age, projection, group) combinations kept
  3. cohort composition before vs after the collapse (age, sex, projection, label group,
     pneumonia prevalence) with standardized mean differences (SMD; < 0.1 = negligible)
  4. label agreement inside each collision set: the survivor's group is, by construction,
     the folder it sits in; the script also checks whether the full 14-finding label
     vectors of the collided images were identical
  5. optionally, per-group counts against the actual exported files

Usage in Jupyter: run this cell, then in a new cell call run(...) - see the bottom of the file.

Usage (Windows command line):
  python chexpert_overwrite_check.py --csv "D:\\CheXpert-v1.0\\train.csv" "D:\\CheXpert-v1.0\\valid.csv" ^
         --labels "D:\\CheXpert-v1.0\\train_visualCheXbert.csv" ^
         --export "<dataset root>" --out chexpert_check

Only pandas and numpy are needed. Nothing is written except into --out.
"""
import argparse, itertools, os, re, sys, glob
import numpy as np
import pandas as pd

FINDINGS = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
            "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
            "Pleural Other", "Fracture", "Support Devices"]

# CheXpert finding -> study label group, as used in the export (VisualCheXbert labels).
# Pneumonia always takes priority. Lung Opacity and Lung Lesion were not mapped: with them the
# rebuilt export does not reproduce the exported uncertain and focal-lesion folders.
GROUP_OF = {
    "Pneumonia": "Pneumonia_Infectious",
    "Edema": "Weakly_Supervised_Uncertain",
    "Consolidation": "Weakly_Supervised_Uncertain",
    "Atelectasis": "Pleural_Extrapulmonary_Volume_Disease", "Pneumothorax": "Pleural_Extrapulmonary_Volume_Disease",
    "Pleural Effusion": "Pleural_Extrapulmonary_Volume_Disease", "Pleural Other": "Pleural_Extrapulmonary_Volume_Disease",
    "Cardiomegaly": "Cardiomegaly",
    "No Finding": "No_Finding",
}
DEFAULT_ORDER = ["Focal_Lesion_Chronic_Change", "Cardiomegaly", "Pleural_Extrapulmonary_Volume_Disease",
                 "No_Finding", "Weakly_Supervised_Uncertain"]
NON_PNEU = ["Weakly_Supervised_Uncertain", "Pleural_Extrapulmonary_Volume_Disease",
            "Focal_Lesion_Chronic_Change", "Cardiomegaly", "No_Finding"]


def _key(p):
    m = re.search(r"(train|valid)/(patient\d+/study\d+/view\d+_\w+\.jpg)", str(p), flags=re.I)
    return (m.group(1).lower() + "/" + m.group(2).lower()) if m else str(p).lower()


def load(csvs, label_csvs=None):
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    if label_csvs:
        # image-level labels (e.g. VisualCheXbert) replace the report labels, matched on the image path
        lab = pd.concat([pd.read_csv(c) for c in label_csvs], ignore_index=True)
        lab["_k"] = lab["Path"].map(_key)
        cols = [f for f in FINDINGS if f in lab.columns]
        lab = lab.drop_duplicates("_k").set_index("_k")[cols]
        df["_k"] = df["Path"].map(_key)
        hit = df["_k"].isin(lab.index)
        print(f"Image-level labels found for {hit.sum():,} of {len(df):,} rows; "
              f"rows without them keep the labels in --csv")
        for f in cols:
            df.loc[hit, f] = df.loc[hit, "_k"].map(lab[f])
        df = df.drop(columns="_k")
    df = df[df["Frontal/Lateral"].astype(str).str.lower() == "frontal"]
    df = df[pd.to_numeric(df["Age"], errors="coerce") >= 65].copy()
    m = df["Path"].str.extract(r"(patient\d+)/(study\d+)/(view\d+)_frontal", flags=re.I)
    df["patient"], df["study"], df["view"] = m[0], m[1], m[2]
    df["Age"] = df["Age"].astype(int)
    df["Sex"] = df["Sex"].fillna("Unknown").astype(str)
    df["proj"] = df["AP/PA"].fillna("NA").astype(str)
    for f in FINDINGS:
        if f in df: df[f] = pd.to_numeric(df[f], errors="coerce")
    return df


def assign_group(df, order):
    pos = {g: np.zeros(len(df), bool) for g in ["Pneumonia_Infectious"] + NON_PNEU}
    for f, g in GROUP_OF.items():
        if f in df: pos[g] |= (df[f].values == 1)
    grp = np.array([None] * len(df), dtype=object)
    for g in ["Pneumonia_Infectious"] + list(order):
        grp[(grp == None) & pos[g]] = g          # noqa: E711
    return grp


def export_counts(root):
    c = {}
    for f in glob.glob(os.path.join(root, "*", "*", "**", "CheXpert_*"), recursive=True):
        g = os.path.basename(os.path.dirname(f))
        c[g] = c.get(g, 0) + 1
    return c


def smd_cont(a, b):
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return 0.0 if s == 0 else (a.mean() - b.mean()) / s


def smd_prop(p1, p2):
    s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return 0.0 if s == 0 else (p1 - p2) / s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--export", default=None, help="exported dataset root with Train/Validation/Testing")
    ap.add_argument("--out", default="chexpert_check")
    ap.add_argument("--order", default=None, help="comma-separated priority of the non-pneumonia groups")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="image-level label file(s), e.g. train_visualCheXbert.csv, used instead of the report labels")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    df = load(a.csv, a.labels)
    say(f"Frontal CheXpert images, age >= 65: {len(df):,} from {df.patient.nunique():,} patients")

    exp = export_counts(a.export) if a.export else None
    # without --export, use the priority that reproduced the export; with it, search all orders
    orders = ([a.order.split(",")] if a.order else
              list(itertools.permutations(NON_PNEU)) if exp else [DEFAULT_ORDER])
    best = None
    for order in orders:
        g = assign_group(df, order)
        lab = df[g != None].copy(); lab["group"] = g[g != None]   # noqa: E711
        lab["fname"] = ("CheXpert_" + lab.patient + "_" + lab.Age.astype(str) + "_" + lab.Sex + "_" +
                        lab.proj + "_" + lab.view + "_frontal")
        kept_counts = lab.drop_duplicates(["group", "fname"]).group.value_counts().to_dict()
        err = sum(abs(kept_counts.get(k, 0) - v) for k, v in exp.items()) if exp else 0
        if best is None or err < best[0]:
            best = (err, order, lab)
        if not exp: break
    err, order, lab = best
    say(f"Group priority used (after Pneumonia): {' > '.join(order)}" + (f"  [best match to export, total abs. difference {err}]" if exp else ""))
    say(f"Labelled images (in a study group): {len(lab):,}")

    # survivor = last written row of each (group, file name); CSV order = export order
    lab["set_id"] = lab.groupby(["group", "fname"]).ngroup()
    lab["set_size"] = lab.groupby("set_id").fname.transform("size")
    lab["kept"] = ~lab.duplicated("set_id", keep="last")
    kept, lost = lab[lab.kept], lab[~lab.kept]
    say(f"Unique exported files: {len(kept):,}   overwritten images: {len(lost):,} ({100*len(lost)/len(lab):.1f}%)")
    say(f"Collision sets (>1 image): {(lab.drop_duplicates('set_id').set_size > 1).sum():,}; "
        f"largest set: {lab.set_size.max()} images")
    say("Overwritten images per set: " + lab.drop_duplicates("set_id").set_size.sub(1).describe()[["mean", "50%", "max"]].round(2).to_string().replace("\n", "; "))
    if exp:
        say("\nPer-group CheXpert files: simulated vs actually exported")
        for gname in ["Pneumonia_Infectious"] + NON_PNEU:
            say(f"  {gname:40s} simulated {kept.group.eq(gname).sum():6,}   exported {exp.get(gname, 0):6,}")

    # 2. coverage
    say("\nCoverage")
    say(f"  Patients: {lab.patient.nunique():,} before, {kept.patient.nunique():,} after "
        f"({100*kept.patient.nunique()/lab.patient.nunique():.1f}% kept)")
    k1 = ["patient", "Age", "proj", "group"]
    say(f"  (patient, age, projection, group) combinations: {len(lab.drop_duplicates(k1)):,} before, "
        f"{len(kept.drop_duplicates(k1)):,} after")
    say(f"  Studies per patient: {lab.groupby('patient').study.nunique().mean():.2f} before, "
        f"{kept.groupby('patient').study.nunique().mean():.2f} after")

    # 3. composition before vs after
    say("\nComposition before (all labelled) vs after (exported) and SMD")
    rows = []
    rows.append(("Age, mean (SD)", f"{lab.Age.mean():.1f} ({lab.Age.std():.1f})", f"{kept.Age.mean():.1f} ({kept.Age.std():.1f})",
                 smd_cont(kept.Age, lab.Age)))
    for col, vals in [("Sex", ["Male", "Female"]), ("proj", ["AP", "PA"]), ("group", ["Pneumonia_Infectious"] + NON_PNEU)]:
        for v in vals:
            p0, p1 = (lab[col] == v).mean(), (kept[col] == v).mean()
            rows.append((f"{col} = {v}", f"{100*p0:.1f}%", f"{100*p1:.1f}%", smd_prop(p1, p0)))
    # kept vs overwritten images directly
    rows.append(("-- kept vs overwritten --", "", "", np.nan))
    rows.append(("Age, mean (SD)", f"{kept.Age.mean():.1f} ({kept.Age.std():.1f})", f"{lost.Age.mean():.1f} ({lost.Age.std():.1f})",
                 smd_cont(kept.Age, lost.Age)))
    for col, vals in [("Sex", ["Male", "Female"]), ("proj", ["AP", "PA"]), ("group", ["Pneumonia_Infectious"] + NON_PNEU)]:
        for v in vals:
            p0, p1 = (kept[col] == v).mean(), (lost[col] == v).mean()
            rows.append((f"{col} = {v}", f"{100*p0:.1f}%", f"{100*p1:.1f}%", smd_prop(p0, p1)))
    comp = pd.DataFrame(rows, columns=["variable", "before / kept", "after / overwritten", "SMD"])
    say(comp.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    comp.to_csv(os.path.join(a.out, "composition_smd.csv"), index=False)
    cut = comp.index[comp.variable.str.startswith("--")][0]
    say(f"Largest |SMD|, before vs after: {comp.SMD[:cut].abs().max():.3f};  kept vs overwritten: {comp.SMD[cut+1:].abs().max():.3f}")

    # 4. label agreement inside collision sets
    multi = lab[lab.set_size > 1]
    fcols = [f for f in FINDINGS if f in lab]
    vec = multi[fcols].fillna(-9).astype(int).astype(str).agg("".join, axis=1)
    agree = vec.groupby(multi.set_id).nunique().eq(1)
    pneu_agree = multi.groupby("set_id")["Pneumonia"].apply(lambda s: s.fillna(-9).nunique() == 1)
    say("\nLabel agreement inside collision sets")
    say(f"  Study label group: identical in 100% of sets (sets are formed within a group folder)")
    say(f"  Binary pneumonia target: identical in 100% of sets (it is defined by the group)")
    say(f"  Pneumonia finding value (1/0/-1/blank): identical in {100*pneu_agree.mean():.1f}% of sets")
    say(f"  Full 14-finding label vector: identical in {100*agree.mean():.1f}% of {len(agree):,} sets")

    # 5. same name in different group folders (expected: different studies, both kept)
    cross = kept.groupby("fname").group.nunique()
    say(f"\nFile names present in more than one group folder: {(cross > 1).sum():,} "
        f"(distinct studies with different labels; both copies were kept)")

    lab.to_csv(os.path.join(a.out, "chexpert_export_simulation.csv"), index=False)
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"\nSaved report and tables to {os.path.abspath(a.out)}")


def run(csv, export=None, out="chexpert_check", labels=None, order=None):
    """Notebook entry point, e.g. run([train_csv, valid_csv], export=..., labels=[visualchexbert_csv])."""
    argv = ["--csv", *([csv] if isinstance(csv, str) else csv), "--out", out]
    if export: argv += ["--export", export]
    if labels: argv += ["--labels", *([labels] if isinstance(labels, str) else labels)]
    if order: argv += ["--order", order]
    main(argv)


if __name__ == "__main__" and not any("ipykernel" in x for x in sys.argv):
    main()
