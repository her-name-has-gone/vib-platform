#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the unified 1,000 Hz dimensionless + 5-band db4 wavelet fingerprint library
for cross-domain matching between real-time IMU streams and historical bearing run-to-failure data.

Usage:
    python scripts/build_life_fingerprints.py --mode sample
    python scripts/build_life_fingerprints.py --mode server --datasets-dir /home/bear/projects/vib_platform/datasets
"""
import argparse
import glob
import json
import math
import os
import re
import numpy as np
import pandas as pd
import pywt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_OUT = os.path.join(BASE, "sample_data", "life_fingerprints_1khz.json")
SAMPLE_XJTU_DIR = os.path.join(
    BASE, "datasets", "XJTU-SY", "XJTU-SY_Bearing_Datasets", "35Hz12kN", "Bearing1_1"
)

WAVELET_BANDS_HZ = ["0-31Hz", "31-62Hz", "62-125Hz", "125-250Hz", "250-500Hz"]


def extract_window_fingerprint(x_1khz, baseline_rms=None, baseline_peak=None):
    """Extract 12-dim dimensionless + 5-band db4 wavelet energy fingerprint from a 1,000 Hz window."""
    x = np.asarray(x_1khz, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 64:
        x = np.pad(x, (0, 64 - len(x)), mode="edge") if len(x) > 0 else np.zeros(64, dtype=np.float64)

    xc = x - np.mean(x)
    rms = float(np.sqrt(np.mean(xc * xc)))
    peak = float(np.max(np.abs(xc)))
    abs_mean = float(np.mean(np.abs(xc)))

    b_rms = float(baseline_rms) if baseline_rms and baseline_rms > 1e-12 else max(rms, 1e-12)
    b_peak = float(baseline_peak) if baseline_peak and baseline_peak > 1e-12 else max(peak, 1e-12)

    rms_ratio = rms / b_rms
    peak_ratio = peak / b_peak

    m2 = float(np.mean(xc * xc))
    if m2 > 1e-24:
        sd = math.sqrt(m2)
        skew = float(np.mean((xc / sd) ** 3))
        kurt = float(np.mean((xc / sd) ** 4))
    else:
        skew = 0.0
        kurt = 3.0

    crest = peak / max(rms, 1e-12)
    impulse = peak / max(abs_mean, 1e-12)

    # 4-level db4 DWT at 1000 Hz -> cA4(0-31.25), cD4(31.25-62.5), cD3(62.5-125), cD2(125-250), cD1(250-500)
    coeffs = pywt.wavedec(xc, "db4", level=4)
    energies = np.array([float(np.sum(c * c)) for c in coeffs], dtype=np.float64)
    tot_e = float(np.sum(energies))
    if tot_e > 1e-24:
        w_ratios = (energies / tot_e).tolist()
    else:
        w_ratios = [0.2, 0.2, 0.2, 0.2, 0.2]

    # Spectral centroid normalized to Nyquist (500 Hz)
    mag = np.abs(np.fft.rfft(xc))
    freqs = np.fft.rfftfreq(len(xc), d=1.0 / 1000.0)
    mag_sum = float(np.sum(mag))
    centroid_norm = float(np.sum(freqs * mag) / mag_sum / 500.0) if mag_sum > 1e-24 else 0.2

    return {
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "rms_ratio": round(rms_ratio, 4),
        "peak_ratio": round(peak_ratio, 4),
        "kurtosis": round(kurt, 4),
        "crest_factor": round(crest, 4),
        "impulse_factor": round(impulse, 4),
        "skewness": round(skew, 4),
        "wavelet_ratios": [round(float(v), 5) for v in w_ratios],
        "spectral_centroid_norm": round(centroid_norm, 5),
    }


def fingerprint_to_vec(fp):
    """Convert fingerprint dict to a standardized 12-dim matching vector."""
    wr = fp["wavelet_ratios"]
    return np.array(
        [
            math.log1p(max(0.0, fp["rms_ratio"])),
            math.log1p(max(0.0, fp["peak_ratio"])),
            min(fp["kurtosis"], 35.0) / 8.0,
            min(fp["crest_factor"], 15.0) / 5.0,
            min(fp["impulse_factor"], 20.0) / 7.0,
            fp["skewness"] / 3.0,
            wr[0] * 3.0,
            wr[1] * 3.0,
            wr[2] * 3.0,
            wr[3] * 3.0,
            wr[4] * 3.0,
            fp["spectral_centroid_norm"] * 2.0,
        ],
        dtype=np.float64,
    )


def _synth_bearing_snapshot(rng, tau, base_rms, max_rms_mult, fault_freq_hz, impact_gain):
    """Synthesize a physically realistic 2-second 1 kHz bearing snapshot at life fraction tau in [0, 1]."""
    fs = 1000.0
    t = np.arange(2000, dtype=np.float64) / fs
    # Smooth healthy shaft harmonics + background noise
    sig = base_rms * (
        0.55 * np.sin(2.0 * math.pi * 35.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 70.0 * t)
        + 0.65 * rng.standard_normal(len(t))
    )
    # Degradation curve: quiet until tau ~ 0.55, then exponential growth + periodic impacts
    if tau > 0.45:
        prog = ((tau - 0.45) / 0.55) ** 2.2
        sig += (base_rms * (max_rms_mult - 1.0) * prog) * (
            0.35 * np.sin(2.0 * math.pi * 160.0 * t)
            + 0.45 * np.sin(2.0 * math.pi * 310.0 * t)
            + 0.5 * rng.standard_normal(len(t))
        )
        # Periodic bearing defect impulses ringing at ~290 Hz (in 250-500 Hz wavelet band)
        n_imp = max(2, int(2.0 * fault_freq_hz))
        period_s = 1.0 / fault_freq_hz
        imp_amp = base_rms * impact_gain * (prog ** 1.15)
        for k in range(n_imp):
            t0 = (k + 0.1 * rng.uniform(-1, 1)) * period_s
            mask = t >= t0
            dt = t[mask] - t0
            valid = dt < 0.025
            dt_v = dt[valid]
            ring = imp_amp * np.exp(-dt_v / 0.0045) * np.sin(2.0 * math.pi * 290.0 * dt_v)
            idx = np.where(mask)[0][valid]
            sig[idx] += ring
    return sig


def build_sample_library():
    """Generate sample_data/life_fingerprints_1khz.json and 5 lightweight XJTU-SY Bearing1_1 CSVs."""
    rng = np.random.default_rng(20261213)
    specs = [
        {
            "id": "XJTU-SY__35Hz12kN__Bearing1_1",
            "dataset": "XJTU-SY",
            "bearing": "Bearing1_1",
            "condition": "35Hz12kN (2100rpm, 12.0kN)",
            "fault_mode": "外圈失效 (Outer race)",
            "total_life_hours": 2.05,
            "total_revs": 258300,
            "base_rms": 0.14,
            "max_rms_mult": 10.5,
            "fault_freq_hz": 107.9,
            "impact_gain": 28.0,
        },
        {
            "id": "XJTU-SY__37.5Hz11kN__Bearing2_1",
            "dataset": "XJTU-SY",
            "bearing": "Bearing2_1",
            "condition": "37.5Hz11kN (2250rpm, 11.0kN)",
            "fault_mode": "内圈失效 (Inner race)",
            "total_life_hours": 8.18,
            "total_revs": 1104750,
            "base_rms": 0.13,
            "max_rms_mult": 8.5,
            "fault_freq_hz": 172.1,
            "impact_gain": 22.0,
        },
        {
            "id": "PRONOSTIA__Learning__Bearing1_1",
            "dataset": "PRONOSTIA_PHM2012",
            "bearing": "Bearing1_1",
            "condition": "1800rpm, 4.0kN",
            "fault_mode": "全寿命退化 (Learning_set)",
            "total_life_hours": 7.78,
            "total_revs": 840900,
            "base_rms": 0.28,
            "max_rms_mult": 7.8,
            "fault_freq_hz": 118.0,
            "impact_gain": 20.0,
        },
        {
            "id": "IMS__2nd_test__Bearing1",
            "dataset": "IMS",
            "bearing": "2nd_test_Bearing1",
            "condition": "2000rpm, 26.69kN",
            "fault_mode": "外圈失效 (Outer race)",
            "total_life_hours": 164.0,
            "total_revs": 19680000,
            "base_rms": 0.077,
            "max_rms_mult": 9.4,
            "fault_freq_hz": 236.4,
            "impact_gain": 26.0,
        },
    ]

    bearings_out = []
    taus = np.linspace(0.05, 1.0, 20)
    for sp in specs:
        stages = []
        base_rms = None
        base_peak = None
        for idx, tau in enumerate(taus):
            sig = _synth_bearing_snapshot(
                rng, float(tau), sp["base_rms"], sp["max_rms_mult"],
                sp["fault_freq_hz"], sp["impact_gain"]
            )
            if idx == 0:
                fp0 = extract_window_fingerprint(sig)
                base_rms = fp0["rms"]
                base_peak = fp0["peak"]
            fp = extract_window_fingerprint(sig, baseline_rms=base_rms, baseline_peak=base_peak)
            fp["progress_pct"] = round(float(tau * 100.0), 1)
            fp["tau"] = round(float(tau), 4)
            stages.append(fp)
        bearings_out.append({
            "id": sp["id"],
            "dataset": sp["dataset"],
            "bearing": sp["bearing"],
            "condition": sp["condition"],
            "fault_mode": sp["fault_mode"],
            "total_life_hours": sp["total_life_hours"],
            "total_revs": sp["total_revs"],
            "stages": stages,
        })

    payload = {
        "version": 1,
        "source": "local_sample",
        "sample_hz": 1000,
        "wavelet": "db4_level4",
        "wavelet_bands_hz": WAVELET_BANDS_HZ,
        "note": "本地演示参考寿命指纹库（含 4 条典型全寿命退化轨迹）；连接 192.168.12.73 后可用 --mode server 从全量真实数据刷新。",
        "bearings": bearings_out,
    }
    os.makedirs(os.path.dirname(SAMPLE_OUT), exist_ok=True)
    with open(SAMPLE_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Also generate 5 lightweight CSV snapshots for XJTU-SY Bearing1_1 so /datasets works locally
    os.makedirs(SAMPLE_XJTU_DIR, exist_ok=True)
    for csv_idx, tau in [(1, 0.05), (30, 0.25), (60, 0.50), (90, 0.75), (123, 1.0)]:
        sig_h = _synth_bearing_snapshot(rng, tau, 0.14, 10.5, 107.9, 28.0)
        # Expand to 4096 rows (match /api/case 4000-pt window)
        sig_h2 = np.concatenate([
            sig_h,
            _synth_bearing_snapshot(rng, tau, 0.14, 10.5, 107.9, 28.0),
            _synth_bearing_snapshot(rng, tau, 0.14, 10.5, 107.9, 28.0),
        ])[:4096]
        sig_v2 = sig_h2 * 0.85 + 0.04 * rng.standard_normal(4096)
        df = pd.DataFrame({
            "Horizontal_vibration_signals": np.round(sig_h2, 6),
            "Vertical_vibration_signals": np.round(sig_v2, 6),
        })
        df.to_csv(os.path.join(SAMPLE_XJTU_DIR, f"{csv_idx}.csv"), index=False)

    print(f"Sample library written -> {SAMPLE_OUT} ({len(bearings_out)} bearings)")
    print(f"Sample XJTU-SY CSVs written -> {SAMPLE_XJTU_DIR}")


def _num_key(path):
    m = re.findall(r"\d+", os.path.basename(path))
    return int(m[-1]) if m else 0


def build_server_library(datasets_dir, out_path):
    """Build 1,000 Hz fingerprint library directly from full datasets on server 192.168.12.73."""
    from scipy.signal import resample_poly

    bearings_out = []
    # 1. XJTU-SY (25.6 kHz -> 1 kHz via resample_poly(x, 5, 128))
    xjtu_root = os.path.join(datasets_dir, "XJTU-SY", "XJTU-SY_Bearing_Datasets")
    cond_meta = {
        "35Hz12kN": (35.0, "2100rpm, 12.0kN"),
        "37.5Hz11kN": (37.5, "2250rpm, 11.0kN"),
        "40Hz10kN": (40.0, "2400rpm, 10.0kN"),
    }
    if os.path.isdir(xjtu_root):
        for cond, (fr_hz, cdesc) in cond_meta.items():
            cdir = os.path.join(xjtu_root, cond)
            if not os.path.isdir(cdir):
                continue
            for bearing in sorted(os.listdir(cdir)):
                bdir = os.path.join(cdir, bearing)
                files = sorted(glob.glob(os.path.join(bdir, "*.csv")), key=_num_key)
                if len(files) < 20:
                    continue
                pick = np.linspace(0, len(files) - 1, 20, dtype=int)
                stages = []
                b_rms = b_peak = None
                for i, fi in enumerate(pick):
                    raw = pd.read_csv(files[fi], usecols=[0], engine="c").to_numpy(dtype=np.float64).ravel()
                    x1k = resample_poly(raw - np.mean(raw), 5, 128)
                    if i == 0:
                        fp0 = extract_window_fingerprint(x1k)
                        b_rms, b_peak = fp0["rms"], fp0["peak"]
                    fp = extract_window_fingerprint(x1k, b_rms, b_peak)
                    tau = (fi + 1) / len(files)
                    fp["progress_pct"] = round(tau * 100.0, 1)
                    fp["tau"] = round(tau, 4)
                    stages.append(fp)
                bearings_out.append({
                    "id": f"XJTU-SY__{cond}__{bearing}",
                    "dataset": "XJTU-SY",
                    "bearing": bearing,
                    "condition": f"{cond} ({cdesc})",
                    "fault_mode": "Full Run-to-Failure",
                    "total_life_hours": round(len(files) / 60.0, 3),
                    "total_revs": int(fr_hz * 60.0 * len(files)),
                    "stages": stages,
                })

    # 2. PRONOSTIA Learning_set (25.6 kHz -> 1 kHz via resample_poly(x, 5, 128))
    pron_learn = os.path.join(
        datasets_dir, "PRONOSTIA_PHM2012", "ieee-phm-2012-data-challenge-dataset", "Learning_set"
    )
    if os.path.isdir(pron_learn):
        for bearing in sorted(os.listdir(pron_learn)):
            bdir = os.path.join(pron_learn, bearing)
            files = sorted(glob.glob(os.path.join(bdir, "acc_*.csv")), key=_num_key)
            if len(files) < 20:
                continue
            with open(files[0], "r", encoding="utf-8", errors="ignore") as f:
                sep = ";" if ";" in f.readline() else ","
            pick = np.linspace(0, len(files) - 1, 20, dtype=int)
            stages = []
            b_rms = b_peak = None
            for i, fi in enumerate(pick):
                df = pd.read_csv(files[fi], sep=sep, header=None, engine="c")
                raw = pd.to_numeric(df.iloc[:, 4], errors="coerce").dropna().to_numpy(dtype=np.float64)
                x1k = resample_poly(raw - np.mean(raw), 5, 128)
                if i == 0:
                    fp0 = extract_window_fingerprint(x1k)
                    b_rms, b_peak = fp0["rms"], fp0["peak"]
                fp = extract_window_fingerprint(x1k, b_rms, b_peak)
                tau = (fi + 1) / len(files)
                fp["progress_pct"] = round(tau * 100.0, 1)
                fp["tau"] = round(tau, 4)
                stages.append(fp)
            cid = re.search(r"Bearing(\d+)_", bearing).group(1)
            fr = {"1": 30.0, "2": 27.5, "3": 25.0}[cid]
            bearings_out.append({
                "id": f"PRONOSTIA__Learning__{bearing}",
                "dataset": "PRONOSTIA_PHM2012",
                "bearing": bearing,
                "condition": f"Cond{cid} ({int(fr*60)}rpm)",
                "fault_mode": "Full Run-to-Failure",
                "total_life_hours": round(len(files) * 10.0 / 3600.0, 3),
                "total_revs": int(fr * 10.0 * len(files)),
                "stages": stages,
            })

    # 3. IMS (20.48 kHz -> 1 kHz via resample_poly(x, 25, 512))
    ims_idx_path = os.path.join(datasets_dir, "IMS", "ims_index.json")
    if os.path.isfile(ims_idx_path):
        import h5py
        with open(ims_idx_path, "r", encoding="utf-8") as f:
            ims_idx = json.load(f)
        with h5py.File(ims_idx["h5_path"], "r") as hf:
            for sname, sinfo in ims_idx["sets"].items():
                k0, k1 = int(sinfo["start_key"]), int(sinfo["end_key"])
                keys = [str(k) for k in range(k0, k1 + 1)]
                pick = np.linspace(0, len(keys) - 1, 20, dtype=int)
                seen = set()
                for ch_str, fmeta in sorted(sinfo["failed_bearings"].items(), key=lambda kv: int(kv[0])):
                    bname = fmeta.get("bearing", ch_str)
                    if bname in seen:
                        continue
                    seen.add(bname)
                    ch = int(ch_str)
                    stages = []
                    b_rms = b_peak = None
                    for i, ki in enumerate(pick):
                        arr = np.asarray(hf[keys[ki]], dtype=np.float64)
                        raw = arr[:, ch, 0] if arr.ndim == 3 else arr[:, ch]
                        x1k = resample_poly(raw - np.mean(raw), 25, 512)
                        if i == 0:
                            fp0 = extract_window_fingerprint(x1k)
                            b_rms, b_peak = fp0["rms"], fp0["peak"]
                        fp = extract_window_fingerprint(x1k, b_rms, b_peak)
                        tau = (ki + 1) / len(keys)
                        fp["progress_pct"] = round(tau * 100.0, 1)
                        fp["tau"] = round(tau, 4)
                        stages.append(fp)
                    bearings_out.append({
                        "id": f"IMS__{sname}__{bname.replace(' ', '_')}",
                        "dataset": "IMS",
                        "bearing": f"{sname}_{bname}",
                        "condition": "2000rpm, 26.69kN",
                        "fault_mode": fmeta.get("fault_mode", "Failure"),
                        "total_life_hours": round(len(keys) * 600.0 / 3600.0, 2),
                        "total_revs": int((2000.0 / 60.0) * 600.0 * len(keys)),
                        "stages": stages,
                    })

    payload = {
        "version": 1,
        "source": "server_192.168.12.73",
        "sample_hz": 1000,
        "wavelet": "db4_level4",
        "wavelet_bands_hz": WAVELET_BANDS_HZ,
        "bearings": bearings_out,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Server library written -> {out_path} ({len(bearings_out)} bearings)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sample", "server"], default="sample")
    parser.add_argument("--datasets-dir", default=os.path.join(BASE, "datasets"))
    parser.add_argument("--out", default=SAMPLE_OUT)
    args = parser.parse_args()
    if args.mode == "sample":
        build_sample_library()
    else:
        build_server_library(args.datasets_dir, args.out)


if __name__ == "__main__":
    main()
