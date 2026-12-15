#!/usr/bin/env python3
"""Quick local verification of channel/electrode matching, SOZ/resect counts,
ictal event pairing, and MNI152 atlas spatial alignment (no .edf download)."""

from __future__ import annotations
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets
from scipy.spatial.distance import cdist

NA_VALUES = ["n/a", "N/A", "NA", "na", "nan", "NaN", ""]
bids_dir = Path("./data/ds004100_meta")

print("=== 1. CHANNELS vs ELECTRODES & SOZ/RESECT COVERAGE ===")
sub_dirs = sorted([p for p in bids_dir.iterdir() if p.is_dir() and p.name.startswith("sub-")])

no_soz, no_resect, bad_overlap_subs, name_mismatch_subs = [], [], [], []
low_xyz_subs = []
all_valid_xyz = []

for sdir in sub_dirs:
    sub = sdir.name
    efiles = sorted(sdir.rglob("*_electrodes.tsv"))
    cfiles = sorted(sdir.rglob("*_task-ictal*_channels.tsv"))
    if not cfiles:
        continue

    edf = pd.read_csv(efiles[0], sep="\t", dtype=str, na_values=NA_VALUES, keep_default_na=True)
    edf["x"] = pd.to_numeric(edf["x"], errors="coerce")
    edf["y"] = pd.to_numeric(edf["y"], errors="coerce")
    edf["z"] = pd.to_numeric(edf["z"], errors="coerce")
    valid_e = edf.dropna(subset=["x", "y", "z"])
    valid_names = set(valid_e["name"].astype(str).str.strip())
    if len(valid_names) > 0:
        all_valid_xyz.append(valid_e[["x", "y", "z"]].to_numpy(dtype=np.float64))
    if len(valid_names) < 20:
        low_xyz_subs.append((sub, len(valid_names), len(edf)))

    run_sets = []
    for cf in cfiles:
        cdf = pd.read_csv(cf, sep="\t", dtype=str, na_values=NA_VALUES, keep_default_na=True)
        sd = cdf["status_description"].fillna("").astype(str).str.lower()
        st = cdf["status"].fillna("").astype(str).str.lower()
        ch_names = set(cdf["name"].astype(str).str.strip())
        soz_ch = set(cdf.loc[sd.str.contains("soz"), "name"].astype(str).str.strip())
        res_ch = set(cdf.loc[sd.str.contains("resect"), "name"].astype(str).str.strip())
        bad_ch = set(cdf.loc[st == "bad", "name"].astype(str).str.strip())
        run_sets.append((frozenset(soz_ch), frozenset(res_ch), frozenset(ch_names)))

        if cf == cfiles[0]:
            unmatched = len(ch_names - set(edf["name"].astype(str).str.strip()))
            if unmatched > 0:
                name_mismatch_subs.append((sub, unmatched, len(ch_names)))
            if len(soz_ch & valid_names) == 0:
                no_soz.append((sub, len(soz_ch), len(valid_names)))
            if len(res_ch & valid_names) == 0:
                no_resect.append((sub, len(res_ch), len(valid_names)))
            if (soz_ch & bad_ch) or (res_ch & bad_ch):
                bad_overlap_subs.append((sub, len(soz_ch & bad_ch), len(res_ch & bad_ch)))

    if len(set(run_sets)) > 1:
        print(f"  [DIFF ACROSS RUNS] {sub} has varying channel labels across ictal runs")

print(f"Channel-vs-Electrode name mismatches: {name_mismatch_subs}")
print(f"Subjects with <20 valid xyz contacts: {low_xyz_subs}")
print(f"Subjects with 0 valid-xyz SOZ contacts: {no_soz}")
print(f"Subjects with 0 valid-xyz RESECT contacts: {no_resect}")
print(f"Subjects where SOZ/RESECT has status=='bad': {bad_overlap_subs[:15]} (total={len(bad_overlap_subs)})")

print("\n=== 2. ICTAL EVENTS TIMING CHECK (213 FILES) ===")
pre_secs, sz_durs, post_secs, irregular_events = [], [], [], []
for sdir in sub_dirs:
    for evf in sorted(sdir.rglob("*_events.tsv")):
        df = pd.read_csv(evf, sep="\t", dtype=str, na_values=NA_VALUES, keep_default_na=True)
        df["onset"] = pd.to_numeric(df["onset"], errors="coerce")
        tt = df["trial_type"].fillna("").str.lower().str.strip()
        onsets = df.loc[tt == "sz onset", "onset"].dropna().tolist()
        offsets = df.loc[tt == "sz offset", "onset"].dropna().tolist()
        ieeg_json = evf.with_name(evf.name.replace("_events.tsv", "_ieeg.json"))
        rec_dur = json.loads(ieeg_json.read_text()).get("RecordingDuration", np.nan) if ieeg_json.exists() else np.nan

        if len(onsets) != 1 or len(offsets) != 1 or offsets[0] <= onsets[0]:
            irregular_events.append((evf.name, onsets, offsets, rec_dur))
        else:
            pre_secs.append(onsets[0])
            sz_durs.append(offsets[0] - onsets[0])
            if pd.notna(rec_dur):
                post_secs.append(float(rec_dur) - offsets[0])

print(f"Irregular events files: {len(irregular_events)} -> {irregular_events[:10]}")
if pre_secs:
    print(f"Pre-ictal window (sz onset, s): min={min(pre_secs):.1f}, p5={np.percentile(pre_secs,5):.1f}, median={np.median(pre_secs):.1f}, max={max(pre_secs):.1f}")
    print(f"Seizure duration (s): min={min(sz_durs):.1f}, p5={np.percentile(sz_durs,5):.1f}, median={np.median(sz_durs):.1f}, max={max(sz_durs):.1f}")
    print(f"Post-ictal window (s): min={min(post_secs):.1f}, p5={np.percentile(post_secs,5):.1f}, median={np.median(post_secs):.1f}, max={max(post_secs):.1f}")

print("\n=== 3. MNI152 ATLAS ALIGNMENT CHECK (NILEARN SCHAEFER-100 + HARVARD-OXFORD SUBCORTICAL) ===")
schaefer = datasets.fetch_atlas_schaefer_2018(n_rois=100, yeo_networks=7, resolution_mm=1)
s_img = nib.load(schaefer.maps)
s_data = np.asarray(s_img.dataobj)
s_labels = [l.decode("utf-8") if isinstance(l, bytes) else str(l) for l in schaefer.labels]
if len(s_labels) == 101:
    s_labels = s_labels[1:]

s_coords = []
for idx in range(1, 101):
    ijk = np.argwhere(s_data == idx)
    s_coords.append(nib.affines.apply_affine(s_img.affine, ijk.mean(axis=0)))
s_coords = np.array(s_coords)

ho = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm")
ho_img = nib.load(ho.maps) if isinstance(ho.maps, (str, Path)) else ho.maps
ho_data = np.asarray(ho_img.dataobj)
ho_labels = [l.decode("utf-8") if isinstance(l, bytes) else str(l) for l in ho.labels]
sub_keep = [
    "Left Thalamus", "Left Caudate", "Left Putamen", "Left Pallidum",
    "Left Hippocampus", "Left Amygdala", "Left Accumbens",
    "Right Thalamus", "Right Caudate", "Right Putamen", "Right Pallidum",
    "Right Hippocampus", "Right Amygdala", "Right Accumbens",
]
sub_coords, sub_names = [], []
for idx, name in enumerate(ho_labels):
    if name in sub_keep:
        ijk = np.argwhere(ho_data == idx)
        if len(ijk) > 0:
            sub_coords.append(nib.affines.apply_affine(ho_img.affine, ijk.mean(axis=0)))
            sub_names.append(name)

all_roi_coords = np.vstack([s_coords, np.array(sub_coords)])
elec_xyz = np.vstack(all_valid_xyz)
min_dists = cdist(elec_xyz, all_roi_coords).min(axis=1)
print(f"Atlas ROIs: {len(s_coords)} cortical + {len(sub_coords)} subcortical = {len(all_roi_coords)} total")
print(f"Atlas bbox X:[{all_roi_coords[:,0].min():.1f},{all_roi_coords[:,0].max():.1f}] "
      f"Y:[{all_roi_coords[:,1].min():.1f},{all_roi_coords[:,1].max():.1f}] "
      f"Z:[{all_roi_coords[:,2].min():.1f},{all_roi_coords[:,2].max():.1f}]")
print(f"Nearest-ROI distance across {len(elec_xyz)} contacts (mm): "
      f"p10={np.percentile(min_dists,10):.1f}, median={np.median(min_dists):.1f}, "
      f"p90={np.percentile(min_dists,90):.1f}, p99={np.percentile(min_dists,99):.1f}, max={min_dists.max():.1f}")