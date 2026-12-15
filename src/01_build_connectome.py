#!/usr/bin/env python3
"""
Phase 1A (Step 3): Build Normative Structural Connectome W & MNI152 Atlas Centroids.
Uses:
  - Cammoun2012 scale033 (Desikan-Killiany 68 cortical + 14 subcortical = 82 ROIs in MNI152)
  - ENIGMA HCP normative DWI structural connectivity (MICA-MNI/ENIGMA)
Verifies 100% anatomical label alignment, builds symmetric log1p + D^{-1/2} W D^{-1/2},
checks spatial distance to ds004100 contacts, and saves data/atlas_connectome.pt.
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from netneurotools.datasets import fetch_cammoun2012
from scipy.spatial.distance import cdist


GITHUB_API_HCP = (
    "https://api.github.com/repos/MICA-MNI/ENIGMA/contents/"
    "enigmatoolbox/datasets/matrices/hcp_connectivity"
)


def download_enigma_hcp_files(cache_dir: Path) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = [
        "strucLabels_ctx.csv",
        "strucLabels_sctx.csv",
        "strucLabels_with_sctx.csv",
        "strucMatrix_ctx.csv",
        "strucMatrix_sctx.csv",
        "strucMatrix_with_sctx.csv",
    ]
    missing = [f for f in needed if not (cache_dir / f).exists()]
    if missing:
        print("Fetching ENIGMA HCP file manifest from GitHub API...")
        req = urllib.request.Request(
            GITHUB_API_HCP, headers={"User-Agent": "isef-epilepsy-research"}
        )
        items = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        url_map = {x["name"]: x["download_url"] for x in items if isinstance(x, dict)}
        for fname in missing:
            url = url_map.get(fname)
            if not url:
                raise RuntimeError(f"Could not find {fname} in ENIGMA hcp_connectivity.")
            print(f"  Downloading {fname}...")
            data = urllib.request.urlopen(url, timeout=60).read()
            (cache_dir / fname).write_bytes(data)
    return {f: cache_dir / f for f in needed}


def parse_enigma_labels(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if len(rows) == 1:
        tokens = [c.strip() for c in rows[0] if c.strip()]
    else:
        tokens = []
        for r in rows:
            vals = [c.strip() for c in r if c.strip()]
            tokens.append(vals[-1])
        if tokens and tokens[0].lower() in {"label", "labels", "name", "names", "x", "region", "regions"}:
            tokens = tokens[1:]
    return tokens


def parse_enigma_matrix(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8").strip()
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]

    def is_float(s: str) -> bool:
        try:
            float(s)
            return True
        except ValueError:
            return False

    if rows and not all(is_float(c.strip()) for c in rows[0][1:]):
        rows = rows[1:]
    if rows and not is_float(rows[0][0].strip()):
        rows = [r[1:] for r in rows]

    return np.array([[float(c.strip()) for c in r] for r in rows], dtype=np.float64)


def canonicalize_dk_label(raw: str) -> tuple[str, str]:
    s = raw.strip().lower().replace('"', "").replace("'", "")
    sub_exact = {
        "laccumb": ("L", "accumbensarea"),
        "lamyg": ("L", "amygdala"),
        "lcaud": ("L", "caudate"),
        "lhippo": ("L", "hippocampus"),
        "lpal": ("L", "pallidum"),
        "lput": ("L", "putamen"),
        "lthal": ("L", "thalamusproper"),
        "raccumb": ("R", "accumbensarea"),
        "ramyg": ("R", "amygdala"),
        "rcaud": ("R", "caudate"),
        "rhippo": ("R", "hippocampus"),
        "rpal": ("R", "pallidum"),
        "rput": ("R", "putamen"),
        "rthal": ("R", "thalamusproper"),
    }
    clean_full = re.sub(r"[^a-z]", "", s)
    if clean_full in sub_exact:
        return sub_exact[clean_full]

    hemi = ""
    if re.match(r"^(lh[_-]|l[_-]|ctx-lh-|left[-_ ]?)", s):
        hemi = "L"
        s = re.sub(r"^(lh[_-]|l[_-]|ctx-lh-|left[-_ ]?)", "", s)
    elif re.match(r"^(rh[_-]|r[_-]|ctx-rh-|right[-_ ]?)", s):
        hemi = "R"
        s = re.sub(r"^(rh[_-]|r[_-]|ctx-rh-|right[-_ ]?)", "", s)

    clean = re.sub(r"[^a-z]", "", s)
    return hemi, clean


def assemble_full_sc_matrix(files: dict[str, Path]) -> tuple[np.ndarray, list[str]]:
    ctx_labels = parse_enigma_labels(files["strucLabels_ctx.csv"])
    sctx_labels = parse_enigma_labels(files["strucLabels_sctx.csv"])
    with_labels = parse_enigma_labels(files["strucLabels_with_sctx.csv"])

    m_ctx = parse_enigma_matrix(files["strucMatrix_ctx.csv"])
    m_sctx = parse_enigma_matrix(files["strucMatrix_sctx.csv"])
    m_with = parse_enigma_matrix(files["strucMatrix_with_sctx.csv"])

    print("ENIGMA shapes:")
    print(f"  ctx_labels={len(ctx_labels)}, sctx_labels={len(sctx_labels)}, with_sctx_labels={len(with_labels)}")
    print(f"  m_ctx={m_ctx.shape}, m_sctx={m_sctx.shape}, m_with_sctx={m_with.shape}")

    n_c, n_s = len(ctx_labels), len(sctx_labels)
    n_tot = len(with_labels)

    if m_with.shape == (n_tot, n_tot):
        return m_with, with_labels

    if m_with.shape == (n_s, n_tot) or m_with.shape == (n_tot, n_s):
        sub_all = m_with if m_with.shape == (n_s, n_tot) else m_with.T
        full = np.zeros((n_tot, n_tot), dtype=np.float64)
        idx_map = {lbl: i for i, lbl in enumerate(with_labels)}
        ctx_idx = [idx_map[l] for l in ctx_labels]
        full[np.ix_(ctx_idx, ctx_idx)] = m_ctx
        sctx_idx = [idx_map[l] for l in sctx_labels]
        for local_r, global_r in enumerate(sctx_idx):
            full[global_r, :] = sub_all[local_r, :]
            full[:, global_r] = sub_all[local_r, :]
        return full, with_labels

    if m_ctx.shape == (n_c, n_c) and m_sctx.shape in {(n_s, n_c), (n_c, n_s)}:
        s_to_c = m_sctx if m_sctx.shape == (n_s, n_c) else m_sctx.T
        labels = ctx_labels + sctx_labels
        full = np.zeros((n_c + n_s, n_c + n_s), dtype=np.float64)
        full[:n_c, :n_c] = m_ctx
        full[n_c:, :n_c] = s_to_c
        full[:n_c, n_c:] = s_to_c.T
        if m_with.shape == (n_s, n_s):
            full[n_c:, n_c:] = m_with
        return full, labels

    raise RuntimeError(
        f"Unexpected ENIGMA matrix shapes: ctx={m_ctx.shape}, sctx={m_sctx.shape}, with_sctx={m_with.shape}"
    )


def main() -> None:
    enigma_dir = Path("./data/enigma_hcp")
    files = download_enigma_hcp_files(enigma_dir)
    w_raw_enigma, enigma_labels = assemble_full_sc_matrix(files)

    camm = fetch_cammoun2012("MNI152NLin2009aSym", verbose=0)
    nii_path = Path(camm["scale033"])
    info_path = nii_path.parent / "atl-Cammoun2012_space-MNI152NLin2009aSym_info.csv"
    info_df = pd.read_csv(info_path)
    s33 = info_df[info_df["scale"] == "scale033"].copy()
    s33 = s33[s33["label"].str.lower() != "brainstem"].sort_values("id").reset_index(drop=True)
    assert len(s33) == 82, f"Expected 82 ROIs in Cammoun-033 (excl. brainstem), got {len(s33)}"

    img = nib.load(str(nii_path))
    vol = np.asarray(img.dataobj)

    camm_key_to_meta: dict[tuple[str, str], dict] = {}
    for _, row in s33.iterrows():
        roi_id = int(row["id"])
        ijk = np.argwhere(vol == roi_id)
        if len(ijk) == 0:
            raise RuntimeError(f"Empty ROI id={roi_id} ({row['label']}) in {nii_path}")
        xyz_mm = nib.affines.apply_affine(img.affine, ijk.mean(axis=0))
        key = (str(row["hemisphere"]).strip().upper(), str(row["label"]).strip().lower())
        camm_key_to_meta[key] = {
            "camm_id": roi_id,
            "name": f"{key[0]}_{key[1]}",
            "hemi": key[0],
            "structure": str(row["structure"]).strip().lower(),
            "yeo_7": str(row["yeo_7"]).strip(),
            "xyz": xyz_mm.astype(np.float64),
        }

    enigma_key_to_idx: dict[tuple[str, str], int] = {}
    unmatched_enigma = []
    for idx, lbl in enumerate(enigma_labels):
        k = canonicalize_dk_label(lbl)
        if k in camm_key_to_meta:
            enigma_key_to_idx[k] = idx
        else:
            unmatched_enigma.append((idx, lbl, k))

    if len(enigma_key_to_idx) != 82:
        raise RuntimeError(
            f"Label alignment failed! Matched {len(enigma_key_to_idx)}/82.\n"
            f"Unmatched ENIGMA: {unmatched_enigma}\n"
            f"Missing Cammoun: {[k for k in camm_key_to_meta if k not in enigma_key_to_idx]}"
        )

    ordered_keys = [
        (str(row["hemisphere"]).strip().upper(), str(row["label"]).strip().lower())
        for _, row in s33.iterrows()
    ]

    perm = [enigma_key_to_idx[k] for k in ordered_keys]
    w_raw = w_raw_enigma[np.ix_(perm, perm)].copy()
    w_raw = np.maximum(0.5 * (w_raw + w_raw.T), 0.0)
    np.fill_diagonal(w_raw, 0.0)

    # log1p + symmetric normalization D^{-1/2} W D^{-1/2}
    w_log = np.log1p(w_raw)
    np.fill_diagonal(w_log, 0.0)
    deg = w_log.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg + 1e-8), 0.0)
    w_norm = (d_inv_sqrt[:, None] * w_log) * d_inv_sqrt[None, :]
    np.fill_diagonal(w_norm, 0.0)

    roi_names = [camm_key_to_meta[k]["name"] for k in ordered_keys]
    roi_hemi = [camm_key_to_meta[k]["hemi"] for k in ordered_keys]
    roi_struct = [camm_key_to_meta[k]["structure"] for k in ordered_keys]
    roi_yeo7 = [camm_key_to_meta[k]["yeo_7"] for k in ordered_keys]
    roi_camm_id = [camm_key_to_meta[k]["camm_id"] for k in ordered_keys]
    roi_coords = np.stack([camm_key_to_meta[k]["xyz"] for k in ordered_keys], axis=0)
    dist_mm = cdist(roi_coords, roi_coords)

    eigvals = np.linalg.eigvalsh(w_norm)
    print("\n[OK] Aligned 82/82 regions cleanly!")
    print(f"  W_raw nonzero edges: {int((w_raw > 0).sum() // 2)} / {82*81//2} possible undirected edges")
    print(f"  W_norm spectral range: [{eigvals.min():.4f}, {eigvals.max():.4f}]")

    for hippo_name in ["L_hippocampus", "R_hippocampus"]:
        h_idx = roi_names.index(hippo_name)
        top5 = np.argsort(w_norm[h_idx])[::-1][:5]
        print(
            f"  Top-5 structural neighbors of {hippo_name}: "
            + ", ".join(f"{roi_names[j]}({w_norm[h_idx, j]:.3f})" for j in top5)
        )

    elec_files = sorted(Path("./data/ds004100_meta").rglob("*_electrodes.tsv"))
    if elec_files:
        xyz_list = []
        for ef in elec_files:
            df_e = pd.read_csv(ef, sep="\t", na_values=["n/a", "N/A", "NA", ""])
            v = df_e[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").dropna()
            xyz_list.append(v.to_numpy(dtype=np.float64))
        all_elec = np.vstack(xyz_list)
        min_d = cdist(all_elec, roi_coords).min(axis=1)
        print(
            f"\nCoordinate sanity check across {len(all_elec)} ds004100 contacts -> 82 ROIs (mm):\n"
            f"  p10={np.percentile(min_d, 10):.1f}, median={np.median(min_d):.1f}, "
            f"p90={np.percentile(min_d, 90):.1f}, p99={np.percentile(min_d, 99):.1f}, max={min_d.max():.1f}"
        )

    out_path = Path("./data/atlas_connectome.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_regions": 82,
        "atlas_name": "Cammoun2012_scale033_excl_brainstem",
        "atlas_nii_path": str(nii_path),
        "roi_names": roi_names,
        "roi_hemi": roi_hemi,
        "roi_structure": roi_struct,
        "roi_yeo7": roi_yeo7,
        "roi_camm_id": torch.tensor(roi_camm_id, dtype=torch.long),
        "roi_coords": torch.tensor(roi_coords, dtype=torch.float32),
        "dist_mm": torch.tensor(dist_mm, dtype=torch.float32),
        "W_raw": torch.tensor(w_raw, dtype=torch.float32),
        "W_log": torch.tensor(w_log, dtype=torch.float32),
        "W_norm": torch.tensor(w_norm, dtype=torch.float32),
    }
    torch.save(payload, out_path)
    print(f"\n[SAVED] {out_path.resolve()} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()