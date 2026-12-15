#!/usr/bin/env python3
"""
Phase 0 (Step 2): Empirical BIDS Metadata Audit for OpenNeuro ds004100.
Does not assume column names or file layouts; discovers exact schema,
coordinate systems, seizure event labels, SOZ/resection/outcome locations,
DWI/anat presence, and optionally queries S3 for raw file sizes (without downloading).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


NA_VALUES = ["n/a", "N/A", "NA", "na", "nan", "NaN", ""]
SEIZURE_REGEX = re.compile(
    r"(?:(?<![a-z])sz(?![a-z])|seiz|ictal|(?<![a-z])eec(?![a-z])|(?<![a-z])ueo(?![a-z]))",
    re.IGNORECASE,
)
SEIZURE_EXCLUDE_REGEX = re.compile(
    r"(?:interictal|postictal|non[-_ ]?seizure|artifact|spik)",
    re.IGNORECASE,
)
LABEL_KEYWORDS = [
    "soz",
    "onset",
    "resect",
    "ablat",
    "epilep",
    "engel",
    "ilae",
    "outcome",
    "target",
    "ez",
    "spik",
    "lesion",
    "zone",
    "lobe",
    "hemi",
    "later",
    "surg",
    "therapy",
]


class ReportLogger:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def log(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def section(self, title: str) -> None:
        bar = "=" * 78
        self.log(f"\n{bar}\n{title}\n{bar}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def extract_subject_id(path: Path) -> str | None:
    for part in path.parts:
        if part.startswith("sub-"):
            return part
    return None


def extract_session_id(path: Path) -> str | None:
    for part in path.parts:
        if part.startswith("ses-"):
            return part
    return None


def safe_read_tsv(path: Path, warnings_list: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(
            path,
            sep="\t",
            dtype=str,
            na_values=NA_VALUES,
            keep_default_na=True,
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except Exception as exc:
        warnings_list.append(f"Failed reading TSV {path}: {exc}")
        return pd.DataFrame()


def safe_read_json(path: Path, warnings_list: list[str]) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {"_raw_json_type": type(data).__name__}
    except Exception as exc:
        warnings_list.append(f"Failed reading JSON {path}: {exc}")
        return {}


def format_counter(counter: Counter[str], top_n: int = 25) -> str:
    if not counter:
        return "{}"
    items = counter.most_common(top_n)
    formatted = ", ".join(f"{k!r}: {v}" for k, v in items)
    if len(counter) > top_n:
        formatted += f", ... (+{len(counter) - top_n} more unique)"
    return "{" + formatted + "}"


def is_seizure_label(text: str) -> bool:
    if not text:
        return False
    if SEIZURE_EXCLUDE_REGEX.search(text):
        return False
    return bool(SEIZURE_REGEX.search(text))


def check_s3_raw_inventory(s3_uri: str, logger: ReportLogger) -> dict[str, Any]:
    logger.section("8. OPTIONAL S3 RAW INVENTORY CHECK (NO FILES DOWNLOADED)")
    cmd = ["aws", "s3", "ls", "--no-sign-request", "--recursive", s3_uri.rstrip("/") + "/"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    except FileNotFoundError:
        logger.log("[WARN] `aws` CLI not found in PATH; skipping S3 check.")
        return {}
    except subprocess.TimeoutExpired:
        logger.log("[WARN] `aws s3 ls` timed out; skipping S3 check.")
        return {}

    if proc.returncode != 0:
        logger.log(f"[WARN] `aws s3 ls` failed (code {proc.returncode}): {proc.stderr.strip()}")
        return {}

    ieeg_exts = (".edf", ".bdf", ".vhdr", ".eeg", ".vmrk", ".set", ".fdt", ".fif", ".mef", ".nwb")
    anat_dwi_exts = (".nii", ".nii.gz")

    subj_ieeg_bytes: defaultdict[str, int] = defaultdict(int)
    subj_ieeg_files: defaultdict[str, int] = defaultdict(int)
    max_single_ieeg: tuple[int, str] = (0, "")
    dwi_subjects: set[str] = set()
    anat_subjects: set[str] = set()
    ext_counts: Counter[str] = Counter()
    ext_bytes: defaultdict[str, int] = defaultdict(int)

    for line in proc.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) != 4 or not parts[2].isdigit():
            continue
        size_b = int(parts[2])
        key = parts[3]
        p = Path(key)
        subj = extract_subject_id(p)

        if key.endswith(".nii.gz"):
            ext = ".nii.gz"
        else:
            ext = p.suffix.lower() or "<no_ext>"
        ext_counts[ext] += 1
        ext_bytes[ext] += size_b

        if subj:
            if "/dwi/" in f"/{key}" and ext in anat_dwi_exts:
                dwi_subjects.add(subj)
            if "/anat/" in f"/{key}" and ext in anat_dwi_exts:
                anat_subjects.add(subj)
            if "/ieeg/" in f"/{key}" and ext in ieeg_exts:
                subj_ieeg_bytes[subj] += size_b
                subj_ieeg_files[subj] += 1
                if size_b > max_single_ieeg[0]:
                    max_single_ieeg = (size_b, key)

    logger.log("File extensions across entire S3 dataset:")
    for ext, cnt in ext_counts.most_common(20):
        gb = ext_bytes[ext] / (1024**3)
        logger.log(f"  {ext:12s}: {cnt:6d} files | {gb:8.3f} GB")

    if subj_ieeg_bytes:
        mb_vals = np.array(list(subj_ieeg_bytes.values()), dtype=np.float64) / (1024**2)
        logger.log(
            f"\nRaw iEEG data on S3: {len(subj_ieeg_bytes)} subjects | "
            f"per-subject MB: min={mb_vals.min():.1f}, median={np.median(mb_vals):.1f}, "
            f"max={mb_vals.max():.1f}, total={mb_vals.sum()/1024:.2f} GB"
        )
        logger.log(
            f"Largest single iEEG file: {max_single_ieeg[0] / (1024**2):.1f} MB ({max_single_ieeg[1]})"
        )
    logger.log(f"Subjects with DWI NIfTI on S3: {len(dwi_subjects)}")
    logger.log(f"Subjects with Anat NIfTI on S3: {len(anat_subjects)}")

    return {
        "dwi_subjects": dwi_subjects,
        "anat_subjects": anat_subjects,
        "subj_ieeg_bytes": dict(subj_ieeg_bytes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0: Empirical BIDS audit for ds004100.")
    parser.add_argument(
        "--bids-dir",
        type=str,
        default="./data/ds004100_meta",
        help="Path to local BIDS metadata folder (default: ./data/ds004100_meta)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./outputs",
        help="Path to save audit report and CSV (default: ./outputs)",
    )
    parser.add_argument(
        "--check-s3",
        action="store_true",
        help="Also inspect raw file sizes and DWI presence on s3://openneuro.org/ds004100 without downloading.",
    )
    parser.add_argument(
        "--s3-uri",
        type=str,
        default="s3://openneuro.org/ds004100",
        help="OpenNeuro S3 URI for optional --check-s3 inspection.",
    )
    args = parser.parse_args()

    bids_dir = Path(args.bids_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    logger = ReportLogger()
    warnings_list: list[str] = []

    if not bids_dir.exists():
        print(f"[ERROR] Directory not found: {bids_dir.resolve()}", file=sys.stderr)
        print("Check working directory (should be ~/isef_epilepsy) or run Step 1 S3 sync.", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # 1. TOP-LEVEL INVENTORY & README
    # ------------------------------------------------------------------
    logger.section("1. TOP-LEVEL BIDS INVENTORY & README")
    logger.log(f"Audited path: {bids_dir.resolve()}")

    top_items = sorted(bids_dir.iterdir(), key=lambda p: (p.is_file(), p.name))
    sub_dirs = [p for p in top_items if p.is_dir() and p.name.startswith("sub-")]
    other_dirs = [p.name for p in top_items if p.is_dir() and not p.name.startswith("sub-")]
    top_files = [p.name for p in top_items if p.is_file()]

    logger.log(f"Top-level files ({len(top_files)}): {top_files}")
    logger.log(f"Top-level non-subject dirs ({len(other_dirs)}): {other_dirs}")
    logger.log(f"Subject directories (`sub-*`): {len(sub_dirs)}")

    desc_path = bids_dir / "dataset_description.json"
    if desc_path.exists():
        desc = safe_read_json(desc_path, warnings_list)
        logger.log("\ndataset_description.json:")
        logger.log(json.dumps(desc, indent=2, ensure_ascii=False))
    else:
        logger.log("\n[WARN] dataset_description.json NOT found.")

    readme_files = sorted([p for p in bids_dir.iterdir() if p.is_file() and p.name.lower().startswith("readme")])
    if readme_files:
        for rf in readme_files:
            content = rf.read_text(encoding="utf-8", errors="replace").strip()
            logger.log(f"\n--- {rf.name} ({len(content)} chars) ---")
            logger.log(content[:6000] + ("\n...[truncated]..." if len(content) > 6000 else ""))
    else:
        logger.log("\n[WARN] No README* file found at root.")

    # ------------------------------------------------------------------
    # 2. PARTICIPANTS.TSV & PARTICIPANTS.JSON
    # ------------------------------------------------------------------
    logger.section("2. PARTICIPANTS.TSV & CLINICAL METADATA AUDIT")
    part_tsv_path = bids_dir / "participants.tsv"
    part_json_path = bids_dir / "participants.json"

    part_df = safe_read_tsv(part_tsv_path, warnings_list)
    part_json = safe_read_json(part_json_path, warnings_list) if part_json_path.exists() else {}

    if part_json:
        logger.log("participants.json descriptions:")
        logger.log(json.dumps(part_json, indent=2, ensure_ascii=False))

    part_by_sub: dict[str, dict[str, Any]] = {}
    part_cols: list[str] = []
    if not part_df.empty:
        part_cols = list(part_df.columns)
        logger.log(f"\nparticipants.tsv shape: {part_df.shape[0]} rows x {part_df.shape[1]} columns")
        logger.log(f"All columns: {part_cols}")

        id_col = "participant_id" if "participant_id" in part_df.columns else part_cols[0]
        logger.log(f"ID column used: `{id_col}` (unique={part_df[id_col].nunique(dropna=True)})")

        for _, row in part_df.iterrows():
            raw_id = str(row[id_col]).strip()
            norm_id = raw_id if raw_id.startswith("sub-") else f"sub-{raw_id}"
            part_by_sub[norm_id] = row.to_dict()

        logger.log("\nColumn-by-column summary of participants.tsv:")
        for col in part_cols:
            s = part_df[col]
            non_null = int(s.notna().sum())
            n_uniq = int(s.nunique(dropna=True))
            logger.log(f"\n  * `{col}`: non-null = {non_null}/{len(part_df)}, unique = {n_uniq}")
            if col == id_col:
                sample_ids = s.dropna().head(5).tolist()
                logger.log(f"    sample IDs: {sample_ids}")
                continue
            if n_uniq <= 30:
                vc = s.fillna("<NA>").value_counts()
                vc_dict = {str(k): int(v) for k, v in vc.items()}
                logger.log(f"    value_counts: {vc_dict}")
            else:
                num = pd.to_numeric(s, errors="coerce")
                if num.notna().sum() > max(5, non_null // 2):
                    logger.log(
                        f"    numeric stats (n={int(num.notna().sum())}): "
                        f"min={num.min():.3g}, median={num.median():.3g}, max={num.max():.3g}"
                    )
                else:
                    vc = s.fillna("<NA>").value_counts().head(15)
                    logger.log(f"    top 15 values: {dict((str(k), int(v)) for k, v in vc.items())}")
    else:
        logger.log("[WARN] participants.tsv is missing or empty.")

    # ------------------------------------------------------------------
    # 3. DIRECTORY & MODALITY SCAN ACROSS SUBJECTS
    # ------------------------------------------------------------------
    logger.section("3. SUBJECT DIRECTORIES, SESSIONS, MODALITIES & DERIVATIVES")
    dir_sub_ids = {p.name for p in sub_dirs}
    tsv_sub_ids = set(part_by_sub.keys())
    all_subjects = sorted(dir_sub_ids | tsv_sub_ids)

    logger.log(f"Total unique subjects (union of dirs and participants.tsv): {len(all_subjects)}")
    logger.log(f"In participants.tsv ONLY (no folder): {sorted(tsv_sub_ids - dir_sub_ids)}")
    logger.log(f"In folders ONLY (no participants.tsv row): {sorted(dir_sub_ids - tsv_sub_ids)}")

    modality_subj_counts: Counter[str] = Counter()
    session_counts: Counter[str] = Counter()
    subj_sessions: defaultdict[str, set[str]] = defaultdict(set)
    subj_modalities: defaultdict[str, set[str]] = defaultdict(set)
    local_dwi_subjects: set[str] = set()
    local_anat_subjects: set[str] = set()
    extra_files: list[Path] = []

    known_modalities = {"ieeg", "anat", "dwi", "func", "fmap", "meg", "eeg", "perf"}
    for sub_dir in sub_dirs:
        sub_id = sub_dir.name
        for p in sub_dir.rglob("*"):
            if p.is_dir():
                if p.name.startswith("ses-"):
                    subj_sessions[sub_id].add(p.name)
                    session_counts[p.name] += 1
                if p.name in known_modalities:
                    subj_modalities[sub_id].add(p.name)
                    modality_subj_counts[p.name] += 1
                    if p.name == "dwi":
                        local_dwi_subjects.add(sub_id)
                    if p.name == "anat":
                        local_anat_subjects.add(sub_id)
            else:
                rel_parts = p.relative_to(sub_dir).parts
                if not any(part in known_modalities for part in rel_parts):
                    extra_files.append(p)

    logger.log(f"Sessions found (subject-level dir counts): {dict(session_counts)}")
    logger.log(f"Modalities found (dir occurrences): {dict(modality_subj_counts)}")
    logger.log(f"Subjects with local `dwi/` folder: {len(local_dwi_subjects)}")
    logger.log(f"Subjects with local `anat/` folder: {len(local_anat_subjects)}")
    if extra_files:
        logger.log(f"Non-modality files inside subject folders ({len(extra_files)}), sample:")
        for ep in extra_files[:15]:
            logger.log(f"  - {ep.relative_to(bids_dir)}")

    for extra_root_name in ["derivatives", "phenotype", "sourcedata"]:
        extra_root = bids_dir / extra_root_name
        if extra_root.exists():
            files = [p for p in extra_root.rglob("*") if p.is_file()]
            logger.log(f"\nFound `{extra_root_name}/` with {len(files)} files. Sample:")
            for fp in sorted(files)[:25]:
                logger.log(f"  - {fp.relative_to(bids_dir)}")

    # Helper to separate raw BIDS files from derivatives
    def non_deriv_files(pattern: str) -> list[Path]:
        files = sorted(bids_dir.rglob(pattern))
        return [f for f in files if "derivatives" not in f.relative_to(bids_dir).parts]

    # ------------------------------------------------------------------
    # 4. ELECTRODES & COORDINATE SYSTEMS
    # ------------------------------------------------------------------
    logger.section("4. ELECTRODES (*_electrodes.tsv) & COORDSYSTEM (*_coordsystem.json)")
    elec_files = non_deriv_files("*_electrodes.tsv")
    coord_files = non_deriv_files("*_coordsystem.json")
    logger.log(f"Found {len(elec_files)} *_electrodes.tsv files and {len(coord_files)} *_coordsystem.json files.")

    coord_key_values: defaultdict[str, Counter[str]] = defaultdict(Counter)
    subj_coord_systems: defaultdict[str, set[str]] = defaultdict(set)
    subj_coord_units: defaultdict[str, set[str]] = defaultdict(set)
    subj_coord_files: defaultdict[str, int] = defaultdict(int)

    for cf in coord_files:
        sub_id = extract_subject_id(cf) or "unknown"
        subj_coord_files[sub_id] += 1
        data = safe_read_json(cf, warnings_list)
        for k, v in data.items():
            v_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
            coord_key_values[k][v_str] += 1
        if "iEEGCoordinateSystem" in data:
            subj_coord_systems[sub_id].add(str(data["iEEGCoordinateSystem"]))
        if "iEEGCoordinateUnits" in data:
            subj_coord_units[sub_id].add(str(data["iEEGCoordinateUnits"]))

    logger.log("\nAll keys & value counts in *_coordsystem.json:")
    for k, cnt in sorted(coord_key_values.items()):
        logger.log(f"  * {k}: {format_counter(cnt, top_n=15)}")

    elec_col_file_counts: Counter[str] = Counter()
    elec_col_nonnull_counts: Counter[str] = Counter()
    elec_cat_values: defaultdict[str, Counter[str]] = defaultdict(Counter)
    elec_total_rows = 0
    elec_valid_xyz_rows = 0
    all_x, all_y, all_z = [], [], []
    file_max_abs_xyz: list[float] = []

    subj_elec_files: defaultdict[str, int] = defaultdict(int)
    subj_elec_total: defaultdict[str, int] = defaultdict(int)
    subj_elec_valid_xyz: defaultdict[str, int] = defaultdict(int)
    subj_elec_cols: defaultdict[str, set[str]] = defaultdict(set)

    for ef in elec_files:
        sub_id = extract_subject_id(ef) or "unknown"
        subj_elec_files[sub_id] += 1
        df = safe_read_tsv(ef, warnings_list)
        if df.empty:
            continue
        elec_total_rows += len(df)
        subj_elec_total[sub_id] += len(df)

        for col in df.columns:
            elec_col_file_counts[col] += 1
            elec_col_nonnull_counts[col] += int(df[col].notna().sum())
            subj_elec_cols[sub_id].add(col)
            if col not in {"name", "x", "y", "z"}:
                vc = df[col].fillna("<NA>").value_counts()
                for val, c in vc.items():
                    elec_cat_values[col][str(val)] += int(c)

        if {"x", "y", "z"}.issubset(df.columns):
            x = pd.to_numeric(df["x"], errors="coerce")
            y = pd.to_numeric(df["y"], errors="coerce")
            z = pd.to_numeric(df["z"], errors="coerce")
            valid = x.notna() & y.notna() & z.notna()
            n_val = int(valid.sum())
            elec_valid_xyz_rows += n_val
            subj_elec_valid_xyz[sub_id] += n_val
            if n_val > 0:
                xv, yv, zv = x[valid].to_numpy(), y[valid].to_numpy(), z[valid].to_numpy()
                all_x.append(xv)
                all_y.append(yv)
                all_z.append(zv)
                file_max_abs_xyz.append(float(np.max(np.abs(np.concatenate([xv, yv, zv])))))

    logger.log(f"\nSubjects with *_electrodes.tsv: {len(subj_elec_files)}")
    logger.log(f"Total electrode rows: {elec_total_rows} | Valid numeric (x,y,z): {elec_valid_xyz_rows}")
    logger.log("Columns across *_electrodes.tsv (column: files_present | non_null_rows):")
    for col, fcnt in elec_col_file_counts.most_common():
        logger.log(f"  * `{col}`: {fcnt}/{len(elec_files)} files | {elec_col_nonnull_counts[col]} non-null rows")

    if all_x:
        xa, ya, za = np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_z)
        logger.log(
            "\nCoordinate range across valid rows:\n"
            f"  x: min={xa.min():.3f}, p5={np.percentile(xa, 5):.3f}, p50={np.median(xa):.3f}, p95={np.percentile(xa, 95):.3f}, max={xa.max():.3f}\n"
            f"  y: min={ya.min():.3f}, p5={np.percentile(ya, 5):.3f}, p50={np.median(ya):.3f}, p95={np.percentile(ya, 95):.3f}, max={ya.max():.3f}\n"
            f"  z: min={za.min():.3f}, p5={np.percentile(za, 5):.3f}, p50={np.median(za):.3f}, p95={np.percentile(za, 95):.3f}, max={za.max():.3f}\n"
            f"  Per-file max(|coord|) min={min(file_max_abs_xyz):.3f}, median={np.median(file_max_abs_xyz):.3f}, max={max(file_max_abs_xyz):.3f}"
        )

    if elec_cat_values:
        logger.log("\nExtra categorical/metadata columns inside *_electrodes.tsv:")
        for col, cnt in elec_cat_values.items():
            logger.log(f"  * `{col}` ({len(cnt)} unique): {format_counter(cnt, top_n=20)}")

    # ------------------------------------------------------------------
    # 5. CHANNELS & IEEG.JSON
    # ------------------------------------------------------------------
    logger.section("5. CHANNELS (*_channels.tsv) & IEEG SIDECARS (*_ieeg.json)")
    chan_files = non_deriv_files("*_channels.tsv")
    ieeg_json_files = non_deriv_files("*_ieeg.json")
    logger.log(f"Found {len(chan_files)} *_channels.tsv files and {len(ieeg_json_files)} *_ieeg.json files.")

    chan_col_file_counts: Counter[str] = Counter()
    chan_cat_values: defaultdict[str, Counter[str]] = defaultdict(Counter)
    subj_chan_files: defaultdict[str, int] = defaultdict(int)
    subj_seeg_counts: defaultdict[str, int] = defaultdict(int)
    subj_ecog_counts: defaultdict[str, int] = defaultdict(int)
    subj_chan_cols: defaultdict[str, set[str]] = defaultdict(set)

    for cf in chan_files:
        sub_id = extract_subject_id(cf) or "unknown"
        subj_chan_files[sub_id] += 1
        df = safe_read_tsv(cf, warnings_list)
        if df.empty:
            continue
        for col in df.columns:
            chan_col_file_counts[col] += 1
            subj_chan_cols[sub_id].add(col)
            if col not in {"name"}:
                vc = df[col].fillna("<NA>").value_counts()
                for val, c in vc.items():
                    chan_cat_values[col][str(val)] += int(c)
        if "type" in df.columns:
            t_upper = df["type"].fillna("").str.upper()
            subj_seeg_counts[sub_id] += int((t_upper == "SEEG").sum())
            subj_ecog_counts[sub_id] += int((t_upper == "ECOG").sum())

    logger.log("Columns across *_channels.tsv:")
    for col, fcnt in chan_col_file_counts.most_common():
        logger.log(f"  * `{col}`: {fcnt}/{len(chan_files)} files")

    for col in sorted(chan_cat_values.keys()):
        logger.log(f"  Value summary `{col}`: {format_counter(chan_cat_values[col], top_n=15)}")

    ieeg_key_values: defaultdict[str, Counter[str]] = defaultdict(Counter)
    subj_ieeg_files: defaultdict[str, int] = defaultdict(int)
    rec_durations: list[float] = []
    for jf in ieeg_json_files:
        sub_id = extract_subject_id(jf) or "unknown"
        subj_ieeg_files[sub_id] += 1
        data = safe_read_json(jf, warnings_list)
        for k, v in data.items():
            if k == "RecordingDuration":
                try:
                    rec_durations.append(float(v))
                except Exception:
                    pass
                continue
            v_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
            ieeg_key_values[k][v_str] += 1

    logger.log("\nSummary of *_ieeg.json keys:")
    for k in sorted(ieeg_key_values.keys()):
        logger.log(f"  * {k}: {format_counter(ieeg_key_values[k], top_n=12)}")
    if rec_durations:
        rd = np.array(rec_durations)
        logger.log(
            f"  * RecordingDuration (sec, n={len(rd)}): "
            f"min={rd.min():.1f}, median={np.median(rd):.1f}, max={rd.max():.1f}"
        )

    # ------------------------------------------------------------------
    # 6. EVENTS & SEIZURE ANNOTATIONS
    # ------------------------------------------------------------------
    logger.section("6. EVENTS (*_events.tsv) & SEIZURE LABELS")
    event_files = non_deriv_files("*_events.tsv")
    event_json_files = non_deriv_files("*_events.json")
    logger.log(f"Found {len(event_files)} *_events.tsv files and {len(event_json_files)} *_events.json files.")

    if event_json_files:
        sample_ev_json = safe_read_json(event_json_files[0], warnings_list)
        logger.log(f"Sample *_events.json ({event_json_files[0].name}):")
        logger.log(json.dumps(sample_ev_json, indent=2, ensure_ascii=False)[:2500])

    ev_col_counts: Counter[str] = Counter()
    ev_col_val_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    ev_col_val_subjects: defaultdict[str, defaultdict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    subj_event_files: defaultdict[str, int] = defaultdict(int)
    subj_sz_events: defaultdict[str, int] = defaultdict(int)
    sz_durations: list[float] = []
    sz_duration_zero_or_na = 0
    sz_onset_valid = 0
    sz_total_rows = 0
    sample_event_tables: list[tuple[str, pd.DataFrame]] = []

    numeric_only_cols = {"onset", "duration", "sample"}

    for ef in event_files:
        sub_id = extract_subject_id(ef) or "unknown"
        subj_event_files[sub_id] += 1
        df = safe_read_tsv(ef, warnings_list)
        if df.empty:
            continue

        for col in df.columns:
            ev_col_counts[col] += 1
            if col not in numeric_only_cols:
                vc = df[col].fillna("<NA>").value_counts()
                for val, c in vc.items():
                    v_str = str(val)
                    ev_col_val_counts[col][v_str] += int(c)
                    ev_col_val_subjects[col][v_str].add(sub_id)

        # Detect seizure candidate rows across all non-numeric columns
        text_cols = [c for c in df.columns if c not in numeric_only_cols]
        sz_mask = pd.Series(False, index=df.index)
        for col in text_cols:
            col_matches = df[col].fillna("").astype(str).apply(is_seizure_label)
            sz_mask = sz_mask | col_matches

        n_sz = int(sz_mask.sum())
        if n_sz > 0:
            subj_sz_events[sub_id] += n_sz
            sz_total_rows += n_sz
            sz_df = df[sz_mask]
            if "onset" in sz_df.columns:
                sz_onset_valid += int(pd.to_numeric(sz_df["onset"], errors="coerce").notna().sum())
            if "duration" in sz_df.columns:
                durs = pd.to_numeric(sz_df["duration"], errors="coerce")
                pos_durs = durs[(durs.notna()) & (durs > 0)]
                sz_durations.extend(pos_durs.tolist())
                sz_duration_zero_or_na += int((durs.isna() | (durs <= 0)).sum())
            if len(sample_event_tables) < 3:
                sample_event_tables.append((str(ef.relative_to(bids_dir)), df.head(15)))

    if not sample_event_tables and event_files:
        for ef in event_files[:2]:
            df = safe_read_tsv(ef, warnings_list)
            if not df.empty:
                sample_event_tables.append((str(ef.relative_to(bids_dir)), df.head(15)))

    logger.log("Columns across *_events.tsv:")
    for col, fcnt in ev_col_counts.most_common():
        logger.log(f"  * `{col}`: {fcnt}/{len(event_files)} files")

    logger.log("\nUnique values in categorical/text columns of *_events.tsv (top 40):")
    for col, cnt in ev_col_val_counts.items():
        logger.log(f"  * Column `{col}` ({len(cnt)} unique values):")
        for val, row_cnt in cnt.most_common(40):
            n_sub = len(ev_col_val_subjects[col][val])
            flag = " <-- [SZ_CANDIDATE]" if is_seizure_label(val) else ""
            logger.log(f"      - {val!r}: {row_cnt} rows across {n_sub} subjects{flag}")

    logger.log(
        f"\nSeizure-candidate rows detected: {sz_total_rows} rows across "
        f"{sum(1 for v in subj_sz_events.values() if v > 0)} subjects."
    )
    if sz_total_rows > 0:
        logger.log(f"  Valid numeric onset: {sz_onset_valid}/{sz_total_rows}")
        logger.log(f"  Duration > 0 count: {len(sz_durations)} | Duration <= 0 or NA: {sz_duration_zero_or_na}")
        if sz_durations:
            da = np.array(sz_durations)
            logger.log(
                f"  Positive durations (sec): min={da.min():.2f}, median={np.median(da):.2f}, max={da.max():.2f}"
            )

    if sample_event_tables:
        logger.log("\nSample rows from *_events.tsv:")
        for rel_p, sdf in sample_event_tables:
            logger.log(f"\n  File: {rel_p}")
            logger.log(sdf.to_string(index=False))

    # ------------------------------------------------------------------
    # 7. KEYWORD SCAN FOR SOZ / RESECTION / CLINICAL OUTCOME LABELS
    # ------------------------------------------------------------------
    logger.section("7. WHERE ARE SOZ, RESECTION & OUTCOME LABELS LOCATED?")
    kw_regex = re.compile("|".join(LABEL_KEYWORDS), re.IGNORECASE)

    def matching_cols(cols: list[str] | set[str]) -> list[str]:
        return sorted([c for c in cols if kw_regex.search(c)])

    logger.log(f"1) participants.tsv matching columns: {matching_cols(part_cols)}")
    logger.log(f"2) *_electrodes.tsv matching columns: {matching_cols(elec_col_file_counts.keys())}")
    logger.log(f"3) *_channels.tsv matching columns: {matching_cols(chan_col_file_counts.keys())}")
    logger.log(f"4) *_events.tsv matching columns: {matching_cols(ev_col_counts.keys())}")

    other_tsvs = [
        p for p in sorted(bids_dir.rglob("*.tsv"))
        if p.name != "participants.tsv"
        and not p.name.endswith("_electrodes.tsv")
        and not p.name.endswith("_channels.tsv")
        and not p.name.endswith("_events.tsv")
        and not p.name.endswith("_scans.tsv")
    ]
    logger.log(f"5) Other *.tsv files outside standard BIDS tables ({len(other_tsvs)}):")
    for op in other_tsvs[:30]:
        df_o = safe_read_tsv(op, warnings_list)
        logger.log(f"   - {op.relative_to(bids_dir)} | cols={list(df_o.columns)}")

    # ------------------------------------------------------------------
    # 8. OPTIONAL S3 CHECK
    # ------------------------------------------------------------------
    s3_info = {}
    if args.check_s3:
        s3_info = check_s3_raw_inventory(args.s3_uri, logger)

    # ------------------------------------------------------------------
    # 9. SUBJECT ELIGIBILITY MATRIX & SUMMARY
    # ------------------------------------------------------------------
    logger.section("9. PER-PATIENT COMPLETENESS & ELIGIBILITY SUMMARY")

    # Detect dynamic clinical columns in participants.tsv (outcome/surgery/localization)
    outcome_cols = [c for c in part_cols if re.search(r"engel|ilae|outcome|free", c, re.I)]
    surg_cols = [c for c in part_cols if re.search(r"surg|resect|ablat|therap|target", c, re.I)]
    loc_cols = [c for c in part_cols if re.search(r"local|lobe|hemi|later|lesion|mri|type", c, re.I)]

    rows_summary: list[dict[str, Any]] = []
    for sub in all_subjects:
        prow = part_by_sub.get(sub, {})
        has_part = sub in part_by_sub
        has_dir = sub in dir_sub_ids
        n_elec_val = subj_elec_valid_xyz.get(sub, 0)
        n_elec_tot = subj_elec_total.get(sub, 0)
        n_chan = subj_chan_files.get(sub, 0)
        n_ieeg_j = subj_ieeg_files.get(sub, 0)
        n_coord = subj_coord_files.get(sub, 0)
        n_ev = subj_event_files.get(sub, 0)
        n_sz = subj_sz_events.get(sub, 0)

        has_outcome = any(pd.notna(prow.get(c)) for c in outcome_cols) if outcome_cols else False
        has_dwi = (sub in local_dwi_subjects) or (sub in s3_info.get("dwi_subjects", set()))
        has_anat = (sub in local_anat_subjects) or (sub in s3_info.get("anat_subjects", set()))

        elec_label_cols = sorted(
            [c for c in subj_elec_cols.get(sub, set()) if re.search(r"soz|resect|ablat|ez|spik", c, re.I)]
        )
        chan_label_cols = sorted(
            [c for c in subj_chan_cols.get(sub, set()) if re.search(r"soz|resect|ablat|ez|spik", c, re.I)]
        )

        has_ieeg_meta = (n_chan > 0) or (n_ieeg_j > 0)
        has_valid_coords = (n_elec_val > 0) and (n_coord > 0)
        has_sz = n_sz > 0

        eligible_core = has_ieeg_meta and has_valid_coords and has_sz
        eligible_with_outcome = eligible_core and has_outcome

        clinical_kv = {
            c: prow.get(c)
            for c in (outcome_cols + surg_cols + loc_cols)
            if c in prow and pd.notna(prow.get(c))
        }

        rows_summary.append(
            {
                "subject_id": sub,
                "in_participants_tsv": has_part,
                "has_subject_dir": has_dir,
                "sessions": ";".join(sorted(subj_sessions.get(sub, set()))),
                "n_ieeg_json": n_ieeg_j,
                "n_channels_tsv": n_chan,
                "n_electrodes_tsv": subj_elec_files.get(sub, 0),
                "n_coordsystem_json": n_coord,
                "n_events_tsv": n_ev,
                "coord_systems": ";".join(sorted(subj_coord_systems.get(sub, set()))),
                "coord_units": ";".join(sorted(subj_coord_units.get(sub, set()))),
                "n_electrodes_total": n_elec_tot,
                "n_electrodes_valid_xyz": n_elec_val,
                "n_seeg_channels": subj_seeg_counts.get(sub, 0),
                "n_ecog_channels": subj_ecog_counts.get(sub, 0),
                "n_seizure_events": n_sz,
                "has_outcome": has_outcome,
                "has_dwi": has_dwi,
                "has_anat": has_anat,
                "elec_label_cols": ";".join(elec_label_cols),
                "chan_label_cols": ";".join(chan_label_cols),
                "clinical_summary": json.dumps(clinical_kv, ensure_ascii=False) if clinical_kv else "",
                "eligible_core_ieeg_coords_sz": eligible_core,
                "eligible_with_outcome": eligible_with_outcome,
            }
        )

    sdf = pd.DataFrame(rows_summary)
    n_tot = len(sdf)
    logger.log(f"Total subjects evaluated: {n_tot}")
    logger.log(f"  1) Has iEEG metadata (*_channels.tsv / *_ieeg.json): {int((sdf['n_channels_tsv'] > 0).sum())}/{n_tot}")
    logger.log(f"  2) Has valid 3D electrode coords + coordsystem:       {int(((sdf['n_electrodes_valid_xyz'] > 0) & (sdf['n_coordsystem_json'] > 0)).sum())}/{n_tot}")
    logger.log(f"  3) Has >= 1 seizure-candidate event in *_events.tsv: {int((sdf['n_seizure_events'] > 0).sum())}/{n_tot}")
    logger.log(f"  4) Has clinical outcome col ({outcome_cols}):       {int(sdf['has_outcome'].sum())}/{n_tot}")
    logger.log(f"  5) Has DWI (local or S3):                            {int(sdf['has_dwi'].sum())}/{n_tot}")
    logger.log(f"  6) Has Anat MRI (local or S3):                       {int(sdf['has_anat'].sum())}/{n_tot}")
    logger.log(f"  ==> ELIGIBLE (iEEG + valid 3D coords + >=1 seizure): {int(sdf['eligible_core_ieeg_coords_sz'].sum())}/{n_tot}")
    logger.log(f"  ==> ELIGIBLE + OUTCOME:                              {int(sdf['eligible_with_outcome'].sum())}/{n_tot}")

    ineligible = sdf[~sdf["eligible_core_ieeg_coords_sz"]]
    if not ineligible.empty:
        logger.log(f"\nExcluded / Incomplete subjects ({len(ineligible)}):")
        for _, r in ineligible.iterrows():
            reasons = []
            if r["n_channels_tsv"] == 0 and r["n_ieeg_json"] == 0:
                reasons.append("no_ieeg_meta")
            if r["n_electrodes_valid_xyz"] == 0:
                reasons.append("no_valid_xyz")
            if r["n_coordsystem_json"] == 0:
                reasons.append("no_coordsystem")
            if r["n_seizure_events"] == 0:
                reasons.append("no_seizure_events")
            logger.log(f"  - {r['subject_id']}: {', '.join(reasons)}")

    if warnings_list:
        logger.log(f"\nWarnings ({len(warnings_list)}):")
        for w in warnings_list[:30]:
            logger.log(f"  ! {w}")

    csv_path = out_dir / "00_audit_subjects.csv"
    report_path = out_dir / "00_audit_report.txt"
    out_dir.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(csv_path, index=False)
    logger.save(report_path)

    print(f"\n[DONE] Saved detailed report to: {report_path.resolve()}")
    print(f"[DONE] Saved per-subject table to: {csv_path.resolve()}")


if __name__ == "__main__":
    main()