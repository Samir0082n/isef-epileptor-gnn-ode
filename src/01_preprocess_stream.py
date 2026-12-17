#!/usr/bin/env python3
"""
Phase 1B (Step 3): Memory-Bounded Streaming Preprocessing for ds004100 (MacBook Air M4 16GB).
Hard RAM ceiling (< 1.0-1.5 GB peak) via:
  1. Subprocess isolation per patient (macOS reclaims 100% RAM after every subject).
  2. MNE preload=False -> crop [onset-120s, min(EOF, offset+60s, onset+300s)] -> pick -> load_data.
  3. 16-channel chunked filtering (Notch 60/120 Hz, Bandpass 10-50 Hz), Hilbert, and EI (with 60/120 Hz notch).
  4. Fixed GridSpec sanity plot alignment + --replot-only mode from existing ./data/cache/*.pt.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import psutil
import torch
from scipy.fft import next_fast_len
from scipy.signal import butter, filtfilt, hilbert, iirnotch, sosfiltfilt
from scipy.spatial.distance import cdist


NA_VALUES = ["n/a", "N/A", "NA", "na", "nan", "NaN", ""]
S3_BUCKET = "s3://openneuro.org/ds004100"
CHUNK_CHANNELS = 16


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2)


def get_peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024.0 ** 2) if sys.platform == "darwin" else ru / 1024.0


def compute_epileptogenicity_index(
    data_uv: np.ndarray,
    sfreq: float,
    onset_rel_s: float,
    good_mask: np.ndarray,
) -> np.ndarray:
    """
    Bartolomei et al. (Brain 2008) Epileptogenicity Index (EI) computed in 16-ch chunks
    on notch-cleaned (60/120 Hz) cropped SEEG: ER = E_high(12-97 Hz) / E_low(3.5-12 Hz).
    """
    n_ch, n_t = data_uv.shape
    t0 = max(0, int((onset_rel_s - 30.0) * sfreq))
    t1 = min(n_t, int((onset_rel_s + 60.0) * sfreq))
    seg_len = t1 - t0
    if seg_len < int(15 * sfreq):
        return np.zeros(n_ch, dtype=np.float32)

    nyq = 0.5 * sfreq
    notches = [iirnotch(f0, Q=30.0, fs=sfreq) for f0 in (60.0, 120.0) if f0 < nyq - 2.0]
    high_max = min(97.0, nyq - 3.0)
    if high_max <= 15.0:
        high_max = nyq - 2.0

    sos_low = butter(4, [3.5, 12.0], btype="bandpass", fs=sfreq, output="sos")
    sos_high = butter(4, [12.0, high_max], btype="bandpass", fs=sfreq, output="sos")

    step = max(1, int(0.25 * sfreq))
    win = max(1, int(1.0 * sfreq))
    n_frames = max(1, (seg_len - win) // step + 1)
    er = np.zeros((n_ch, n_frames), dtype=np.float64)

    for c0 in range(0, n_ch, CHUNK_CHANNELS):
        c1 = min(n_ch, c0 + CHUNK_CHANNELS)
        seg_c = data_uv[c0:c1, t0:t1].astype(np.float64)
        for b_n, a_n in notches:
            seg_c = filtfilt(b_n, a_n, seg_c, axis=1)
        x_low = sosfiltfilt(sos_low, seg_c, axis=1)
        x_high = sosfiltfilt(sos_high, seg_c, axis=1)
        for k in range(n_frames):
            s = k * step
            e_l = np.mean(x_low[:, s:s + win] ** 2, axis=1)
            e_h = np.mean(x_high[:, s:s + win] ** 2, axis=1)
            er[c0:c1, k] = e_h / (e_l + 1e-6)
        del seg_c, x_low, x_high

    onset_frame = int(max(1, min(n_frames - 2, (onset_rel_s * sfreq - t0) / step)))
    pre_end = max(2, int(onset_frame * 0.7))
    er_base = np.mean(er[:, :pre_end], axis=1, keepdims=True)
    er_norm = er / (er_base + 1e-6)

    v = 0.5
    lam = 8.0
    alarm_frames = np.full(n_ch, n_frames - 1, dtype=np.float64)
    search_start = max(1, pre_end)

    for c in range(n_ch):
        if not good_mask[c]:
            alarm_frames[c] = float(n_frames)
            continue
        u = 0.0
        u_min = 0.0
        found = False
        for k in range(search_start, n_frames):
            u += er_norm[c, k] - 1.0 - v
            if u < u_min:
                u_min = u
            if (u - u_min) > lam:
                alarm_frames[c] = float(k)
                found = True
                break
        if not found:
            alarm_frames[c] = float(search_start + np.argmax(er_norm[c, search_start:]))

    valid_alarms = alarm_frames[good_mask]
    n0 = float(np.min(valid_alarms)) if len(valid_alarms) > 0 else float(onset_frame)
    tau_frames = 4.0
    h_frames = max(4, int(5.0 / 0.25))

    ei_raw = np.zeros(n_ch, dtype=np.float64)
    for c in range(n_ch):
        if not good_mask[c]:
            continue
        nd = int(min(n_frames - 1, max(0, alarm_frames[c])))
        end_k = min(n_frames, nd + h_frames)
        mean_er = float(np.mean(er_norm[c, nd:end_k]))
        ei_raw[c] = mean_er / max(1.0, (alarm_frames[c] - n0 + tau_frames))

    max_ei = float(np.max(ei_raw))
    if max_ei > 0:
        ei_raw /= max_ei
    return ei_raw.astype(np.float32)


def preprocess_signal_to_envelope(
    data_uv: np.ndarray,
    sfreq: float,
    onset_rel_s: float,
    target_fs: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Channel-chunked (16 ch) pipeline to keep peak RAM < 200 MB even at 1024 Hz / 230 ch:
      1. Notch 60 Hz (+120 Hz if < Nyquist-2)
      2. Bandpass 10-50 Hz (Butterworth 4th order sosfiltfilt)
      3. Analytic Hilbert envelope in uV -> log1p
      4. Z-score using pre-ictal baseline [-120s, -20s] relative to onset
      5. Smooth block-average downsample to target_fs (2.0 Hz)
    """
    n_ch, n_t = data_uv.shape
    nyq = 0.5 * sfreq
    notches = [iirnotch(f0, Q=30.0, fs=sfreq) for f0 in (60.0, 120.0) if f0 < nyq - 2.0]
    sos_bp = butter(4, [10.0, 50.0], btype="bandpass", fs=sfreq, output="sos")
    n_fft = next_fast_len(n_t)

    pre_start_t = max(0.0, onset_rel_s - 120.0)
    pre_end_t = max(pre_start_t + 10.0, onset_rel_s - 20.0)
    b0 = int(pre_start_t * sfreq)
    b1 = min(n_t, int(pre_end_t * sfreq))
    if b1 <= b0 + int(5 * sfreq):
        b0, b1 = 0, max(int(5 * sfreq), int(onset_rel_s * sfreq))

    bin_samples = max(1, int(round(sfreq / target_fs)))
    n_bins = n_t // bin_samples
    if n_bins < 10:
        raise RuntimeError(f"Too few time bins after downsampling: {n_bins}")

    env_ds = np.zeros((n_ch, n_bins), dtype=np.float32)
    times_ds = (np.arange(n_bins, dtype=np.float32) + 0.5) * (bin_samples / sfreq)

    for c0 in range(0, n_ch, CHUNK_CHANNELS):
        c1 = min(n_ch, c0 + CHUNK_CHANNELS)
        x = data_uv[c0:c1].astype(np.float64)

        for b_n, a_n in notches:
            x = filtfilt(b_n, a_n, x, axis=1)

        x_bp = sosfiltfilt(sos_bp, x, axis=1)
        del x

        analytic = hilbert(x_bp, N=n_fft, axis=1)[:, :n_t]
        del x_bp

        log_env = np.log1p(np.abs(analytic))
        del analytic

        mu = np.mean(log_env[:, b0:b1], axis=1, keepdims=True)
        sd = np.std(log_env[:, b0:b1], axis=1, keepdims=True) + 1e-6
        z_env = (log_env - mu) / sd
        del log_env

        trimmed = z_env[:, : n_bins * bin_samples]
        env_ds[c0:c1] = trimmed.reshape(c1 - c0, n_bins, bin_samples).mean(axis=2).astype(np.float32)
        del z_env, trimmed

    return env_ds, times_ds


def save_sanity_plot(
    sub_id: str,
    seizure_dict: dict[str, Any],
    soz_mask: np.ndarray,
    good_mask: np.ndarray,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = seizure_dict["env"].numpy()
    t = seizure_dict["times"].numpy() - float(seizure_dict["onset_rel_s"])
    valid_soz = soz_mask & good_mask
    valid_non = (~soz_mask) & good_mask

    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[42, 1.3],
        height_ratios=[1.15, 1.85],
        hspace=0.08,
        wspace=0.03,
        left=0.08,
        right=0.92,
        top=0.92,
        bottom=0.09,
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    cax = fig.add_subplot(gs[1, 1])

    if valid_soz.any():
        m_soz = env[valid_soz].mean(axis=0)
        s_soz = env[valid_soz].std(axis=0)
        ax0.plot(t, m_soz, color="#d62728", lw=2.0, label=f"SOZ contacts (n={int(valid_soz.sum())})")
        ax0.fill_between(t, m_soz - s_soz, m_soz + s_soz, color="#d62728", alpha=0.18)
    if valid_non.any():
        m_non = env[valid_non].mean(axis=0)
        s_non = env[valid_non].std(axis=0)
        ax0.plot(t, m_non, color="#1f77b4", lw=1.6, label=f"Non-SOZ contacts (n={int(valid_non.sum())})")
        ax0.fill_between(t, m_non - s_non, m_non + s_non, color="#1f77b4", alpha=0.12)

    ax0.axvline(0.0, color="black", ls="--", lw=1.5, label="sz onset")
    if float(seizure_dict["offset_rel_s"]) > float(seizure_dict["onset_rel_s"]):
        ax0.axvline(
            float(seizure_dict["offset_rel_s"]) - float(seizure_dict["onset_rel_s"]),
            color="gray", ls=":", lw=1.2, label="sz offset"
        )
    ax0.axvspan(-120.0, -20.0, color="green", alpha=0.07, label="baseline [-120,-20s]")
    ax0.set_xlim(float(t[0]), float(t[-1]))
    ax0.set_ylabel("Z-scored log-Hilbert (10-50 Hz)")
    ax0.set_title(f"{sub_id} | {seizure_dict['run_name']} | 2.0 Hz Envelope Sanity Check")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(alpha=0.25)
    plt.setp(ax0.get_xticklabels(), visible=False)

    order = np.concatenate([np.where(valid_soz)[0], np.where(valid_non)[0]])
    if len(order) > 0:
        im = ax1.imshow(
            env[order],
            aspect="auto",
            interpolation="nearest",
            extent=[float(t[0]), float(t[-1]), len(order), 0],
            vmin=-2.0,
            vmax=6.0,
            cmap="inferno",
        )
        plt.colorbar(im, cax=cax, label="z-score")
    if valid_soz.any():
        ax1.axhline(int(valid_soz.sum()), color="cyan", lw=1.5, ls="--")
    ax1.axvline(0.0, color="white", ls="--", lw=1.3)
    if float(seizure_dict["offset_rel_s"]) > float(seizure_dict["onset_rel_s"]):
        ax1.axvline(
            float(seizure_dict["offset_rel_s"]) - float(seizure_dict["onset_rel_s"]),
            color="lightgray", ls=":", lw=1.0
        )
    ax1.set_xlim(float(t[0]), float(t[-1]))
    ax1.set_xlabel("Time relative to seizure onset (s)")
    ax1.set_ylabel("Contacts (SOZ top | Non-SOZ bottom)")

    plt.savefig(out_dir / f"{sub_id}_{seizure_dict['run_name']}.png", dpi=150)
    plt.close(fig)


def replot_from_cache(
    cache_dir: Path,
    sanity_dir: Path,
    subjects: list[str] | None = None,
    max_plots: int | None = None,
) -> None:
    pt_files = sorted(cache_dir.glob("sub-*.pt"))
    if subjects:
        pt_files = [p for p in pt_files if p.stem in set(subjects)]
    if max_plots is not None:
        pt_files = pt_files[:max_plots]
    if not pt_files:
        print("[WARN] No cached .pt files found to replot.")
        return
    for p in pt_files:
        d = torch.load(p, weights_only=False)
        if not d.get("seizures"):
            continue
        save_sanity_plot(
            d["subject_id"],
            d["seizures"][0],
            d["soz_mask"].numpy(),
            d["good_mask"].numpy(),
            sanity_dir,
        )
        print(f"[REPLOT] Saved aligned sanity figure for {d['subject_id']}")


def process_patient(
    sub_row: pd.Series,
    bids_meta_dir: Path,
    atlas: dict[str, Any],
    cache_dir: Path,
    tmp_root: Path,
    lam_mm: float = 10.0,
    target_fs: float = 2.0,
    max_post_onset_s: float = 300.0,
    save_plot: bool = False,
    sanity_dir: Path = Path("./outputs/sanity_envelopes"),
    overwrite: bool = False,
) -> bool:
    sub_id = str(sub_row["subject_id"])
    out_pt = cache_dir / f"{sub_id}.pt"
    if out_pt.exists() and not overwrite:
        print(f"[SKIP] {sub_id} already cached at {out_pt.name}")
        return True

    sub_meta_dir = bids_meta_dir / sub_id / "ses-presurgery" / "ieeg"
    elec_files = sorted(sub_meta_dir.glob("*_electrodes.tsv"))
    ictal_ev_files = sorted(sub_meta_dir.glob("*_task-ictal*_events.tsv"))
    if not elec_files or not ictal_ev_files:
        print(f"[WARN] {sub_id}: missing electrodes or ictal events.")
        return False

    edf_df = pd.read_csv(elec_files[0], sep="\t", dtype=str, na_values=NA_VALUES, keep_default_na=True)
    edf_df["name"] = edf_df["name"].astype(str).str.strip()
    for ax in ["x", "y", "z"]:
        edf_df[ax] = pd.to_numeric(edf_df[ax], errors="coerce")
    edf_valid = edf_df.dropna(subset=["x", "y", "z"]).reset_index(drop=True)
    if edf_valid.empty:
        print(f"[WARN] {sub_id}: 0 valid electrode coordinates.")
        return False

    xyz_all = edf_valid[["x", "y", "z"]].to_numpy(dtype=np.float64)
    assert np.max(np.abs(xyz_all)) < 150.0, f"{sub_id}: unexpected coordinate scale > 150mm"

    first_ch_file = ictal_ev_files[0].with_name(ictal_ev_files[0].name.replace("_events.tsv", "_channels.tsv"))
    ch_df = pd.read_csv(first_ch_file, sep="\t", dtype=str, na_values=NA_VALUES, keep_default_na=True)
    ch_df["name"] = ch_df["name"].astype(str).str.strip()
    ch_meta = ch_df.set_index("name")

    valid_names: list[str] = []
    xyz_list: list[np.ndarray] = []
    good_list: list[bool] = []
    soz_list: list[bool] = []
    resect_list: list[bool] = []

    for _, row in edf_valid.iterrows():
        cname = row["name"]
        if cname not in ch_meta.index:
            continue
        cinfo = ch_meta.loc[cname]
        if isinstance(cinfo, pd.DataFrame):
            cinfo = cinfo.iloc[0]
        ctype = str(cinfo.get("type", "")).upper()
        if ctype not in {"SEEG", "ECOG"}:
            continue
        status = str(cinfo.get("status", "")).lower()
        sdesc = str(cinfo.get("status_description", "")).lower()
        valid_names.append(cname)
        xyz_list.append(np.array([row["x"], row["y"], row["z"]], dtype=np.float64))
        good_list.append(status == "good")
        soz_list.append("soz" in sdesc)
        resect_list.append("resect" in sdesc)

    if len(valid_names) == 0:
        print(f"[WARN] {sub_id}: 0 valid SEEG/ECOG channels with xyz.")
        return False

    xyz = np.vstack(xyz_list)
    good_mask = np.array(good_list, dtype=bool)
    soz_mask = np.array(soz_list, dtype=bool)
    resect_mask = np.array(resect_list, dtype=bool)

    if not soz_mask.any() and not resect_mask.any():
        print(f"[WARN] {sub_id}: 0 SOZ and 0 RESECT contacts, skipping.")
        return False

    roi_coords = atlas["roi_coords"].numpy().astype(np.float64)
    dists = cdist(xyz, roi_coords)
    raw_g = np.exp(-dists / lam_mm)
    G = raw_g / (raw_g.sum(axis=1, keepdims=True) + 1e-8)

    nearest_roi = np.argmin(dists, axis=1)
    soz_regions = np.zeros(82, dtype=bool)
    resect_regions = np.zeros(82, dtype=bool)
    sampled_regions = np.zeros(82, dtype=bool)
    for c_idx, r_idx in enumerate(nearest_roi):
        sampled_regions[r_idx] = True
        if soz_mask[c_idx]:
            soz_regions[r_idx] = True
        if resect_mask[c_idx]:
            resect_regions[r_idx] = True

    tmp_sub_dir = tmp_root / sub_id
    tmp_ieeg_dir = tmp_sub_dir / "ses-presurgery" / "ieeg"
    tmp_ieeg_dir.mkdir(parents=True, exist_ok=True)

    seizures_out: list[dict[str, Any]] = []
    try:
        s3_src = f"{S3_BUCKET}/{sub_id}/ses-presurgery/ieeg"
        cmd = [
            "aws", "s3", "sync", "--no-sign-request", "--only-show-errors",
            s3_src, str(tmp_ieeg_dir),
            "--exclude", "*task-interictal*",
        ]
        print(f"[STREAM] {sub_id} | Downloading ictal EDFs -> {tmp_ieeg_dir}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"aws s3 sync failed for {sub_id}: {proc.stderr.strip()}")

        for evf in ictal_ev_files:
            ev_df = pd.read_csv(evf, sep="\t", dtype=str, na_values=NA_VALUES, keep_default_na=True)
            ev_df["onset"] = pd.to_numeric(ev_df["onset"], errors="coerce")
            tt = ev_df["trial_type"].fillna("").str.lower().str.strip()
            sz_onset = float(ev_df.loc[tt == "sz onset", "onset"].iloc[0])
            sz_offset = float(ev_df.loc[tt == "sz offset", "onset"].iloc[0])

            edf_name = evf.name.replace("_events.tsv", "_ieeg.edf")
            edf_path = tmp_ieeg_dir / edf_name
            if not edf_path.exists():
                print(f"  [WARN] Missing EDF after sync: {edf_name}")
                continue

            raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
            max_t = float(raw.times[-1])
            tmin = max(0.0, sz_onset - 120.0)
            tmax = min(max_t, sz_offset + 60.0, sz_onset + max_post_onset_s)

            if tmax <= sz_onset + 5.0:
                print(f"  [WARN] Skipping {edf_name}: tmax={tmax:.1f} <= onset+5")
                raw.close()
                del raw
                continue

            raw.crop(tmin=tmin, tmax=tmax)

            raw_ch_map = {ch.strip(): ch for ch in raw.ch_names}
            picks = [raw_ch_map[c] for c in valid_names if c in raw_ch_map]
            if len(picks) != len(valid_names):
                print(f"  [WARN] {edf_name}: channel mismatch vs electrodes.tsv, skipping run.")
                raw.close()
                del raw
                continue

            raw.pick(picks)
            raw.load_data()
            sfreq = float(raw.info["sfreq"])

            try:
                data_uv = raw.get_data(units="uV").astype(np.float32)
            except Exception:
                d = raw.get_data()
                if np.median(np.abs(d)) < 1e-2:
                    d = d * 1e6
                data_uv = d.astype(np.float32)
                del d

            raw.close()
            del raw
            gc.collect()

            onset_rel = sz_onset - tmin
            offset_rel = min(sz_offset, tmax) - tmin

            ei_scores = compute_epileptogenicity_index(data_uv, sfreq, onset_rel, good_mask)
            env_ds, times_ds = preprocess_signal_to_envelope(
                data_uv, sfreq, onset_rel, target_fs=target_fs
            )

            del data_uv
            gc.collect()

            run_name = evf.name.replace(f"{sub_id}_ses-presurgery_", "").replace("_events.tsv", "")
            sz_entry = {
                "run_name": run_name,
                "sfreq_orig": sfreq,
                "fs_env": target_fs,
                "onset_rel_s": onset_rel,
                "offset_rel_s": offset_rel,
                "duration_orig_s": sz_offset - sz_onset,
                "env": torch.from_numpy(env_ds),
                "times": torch.from_numpy(times_ds),
                "ei_scores": torch.from_numpy(ei_scores),
            }
            seizures_out.append(sz_entry)
            print(
                f"  -> {run_name}: sfreq={sfreq:.0f}Hz, crop=[{tmin:.0f},{tmax:.0f}]s, "
                f"env={env_ds.shape}, PeakRSS={get_peak_rss_mb():.0f} MB"
            )

        if not seizures_out:
            print(f"[WARN] {sub_id}: 0 valid seizures extracted.")
            return False

        if save_plot:
            save_sanity_plot(sub_id, seizures_out[0], soz_mask, good_mask, sanity_dir)

        clin = json.loads(sub_row["clinical_summary"]) if pd.notna(sub_row["clinical_summary"]) and sub_row["clinical_summary"] else {}
        payload = {
            "subject_id": sub_id,
            "implant": "SEEG" if int(sub_row["n_seeg_channels"]) > 0 else "ECOG",
            "clinical": clin,
            "ch_names": valid_names,
            "xyz_mm": torch.tensor(xyz, dtype=torch.float32),
            "G": torch.tensor(G, dtype=torch.float32),
            "nearest_roi": torch.tensor(nearest_roi, dtype=torch.long),
            "good_mask": torch.tensor(good_mask, dtype=torch.bool),
            "soz_mask": torch.tensor(soz_mask, dtype=torch.bool),
            "resect_mask": torch.tensor(resect_mask, dtype=torch.bool),
            "sampled_regions": torch.tensor(sampled_regions, dtype=torch.bool),
            "soz_regions": torch.tensor(soz_regions, dtype=torch.bool),
            "resect_regions": torch.tensor(resect_regions, dtype=torch.bool),
            "seizures": seizures_out,
        }
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_pt)
        print(
            f"[SAVED] {out_pt.name}: {len(seizures_out)} seizures, {len(valid_names)} contacts "
            f"(SOZ={int(soz_mask.sum())}, RES={int(resect_mask.sum())}, bad={int((~good_mask).sum())}), "
            f"size={out_pt.stat().st_size / (1024**2):.2f} MB | PeakRSS={get_peak_rss_mb():.0f} MB"
        )
        return True

    finally:
        shutil.rmtree(tmp_sub_dir, ignore_errors=True)
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-preprocess ds004100 into compact .pt cache.")
    parser.add_argument("--subjects", nargs="*", default=None, help="Explicit subject IDs to process.")
    parser.add_argument("--max-patients", type=int, default=None, help="Limit number of patients.")
    parser.add_argument("--n-sanity-plots", type=int, default=3, help="Save sanity plots for first K patients.")
    parser.add_argument("--lam-mm", type=float, default=10.0, help="Lead-field length scale (mm).")
    parser.add_argument("--target-fs", type=float, default=2.0, help="Envelope sampling rate (Hz).")
    parser.add_argument("--overwrite", action="store_true", help="Re-process even if .pt cache already exists.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate aligned sanity plots from ./data/cache/*.pt without S3 downloads.")
    parser.add_argument("--single-subject", type=str, default=None, help="Internal worker flag for 1 patient.")
    parser.add_argument("--save-plot", action="store_true", help="Internal worker flag to save sanity plot.")
    args = parser.parse_args()

    cache_dir = Path("./data/cache")
    sanity_dir = Path("./outputs/sanity_envelopes")

    if args.replot_only:
        replot_from_cache(cache_dir, sanity_dir, subjects=args.subjects, max_plots=args.n_sanity_plots)
        return

    audit_df = pd.read_csv("./outputs/00_audit_subjects.csv")
    tmp_root = Path("./data/tmp_patient")
    bids_meta_dir = Path("./data/ds004100_meta")

    if args.single_subject:
        atlas = torch.load("./data/atlas_connectome.pt", weights_only=False)
        row_df = audit_df[audit_df["subject_id"] == args.single_subject]
        if row_df.empty:
            raise SystemExit(f"Subject not found in audit CSV: {args.single_subject}")
        ok = process_patient(
            sub_row=row_df.iloc[0],
            bids_meta_dir=bids_meta_dir,
            atlas=atlas,
            cache_dir=cache_dir,
            tmp_root=tmp_root,
            lam_mm=args.lam_mm,
            target_fs=args.target_fs,
            save_plot=args.save_plot,
            sanity_dir=sanity_dir,
            overwrite=args.overwrite,
        )
        sys.exit(0 if ok else 1)

    elig = audit_df[
        (audit_df["eligible_with_outcome"] == True) & (audit_df["subject_id"] != "sub-HUP132")
    ].copy()
    if args.subjects:
        elig = elig[elig["subject_id"].isin(args.subjects)]
    if args.max_patients is not None:
        elig = elig.head(args.max_patients)

    print(f"Queued {len(elig)} patients (isolated subprocess mode, strict < 2.5 GB RAM).")
    ok_count = 0
    failed = []
    for idx, (_, row) in enumerate(elig.iterrows()):
        sub_id = str(row["subject_id"])
        out_pt = cache_dir / f"{sub_id}.pt"
        if out_pt.exists() and not args.overwrite:
            print(f"[SKIP] {sub_id} already cached.")
            ok_count += 1
            continue

        cmd = [
            sys.executable,
            __file__,
            "--single-subject", sub_id,
            "--lam-mm", str(args.lam_mm),
            "--target-fs", str(args.target_fs),
        ]
        if idx < args.n_sanity_plots:
            cmd.append("--save-plot")
        if args.overwrite:
            cmd.append("--overwrite")

        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0:
            ok_count += 1
        else:
            failed.append(sub_id)

    if tmp_root.exists() and not any(tmp_root.iterdir()):
        tmp_root.rmdir()

    print(f"\n[COMPLETE] Processed {ok_count}/{len(elig)} patients. Failed/Skipped: {failed}")


if __name__ == "__main__":
    main()