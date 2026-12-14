#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Server-side feature & S-N metric extraction for XJTU-SY, PRONOSTIA_PHM2012, IMS, and PANBO.

Runs on 192.168.12.73 under /home/bear/projects/vib_platform/ and writes:
    /home/bear/projects/vib_platform/sn_analysis/sn_summary.json
"""
import concurrent.futures
import glob
import json
import math
import os
import re
import time
import numpy as np
import pandas as pd

BASE = "/home/bear/projects/vib_platform"
DATASETS_DIR = os.path.join(BASE, "datasets")
OUT_DIR = os.path.join(BASE, "sn_analysis")
OUT_JSON = os.path.join(OUT_DIR, "sn_summary.json")

XJTU_CONDITIONS = {
    "35Hz12kN": {"rpm": 2100.0, "fr_hz": 35.0, "load_kn": 12.0},
    "37.5Hz11kN": {"rpm": 2250.0, "fr_hz": 37.5, "load_kn": 11.0},
    "40Hz10kN": {"rpm": 2400.0, "fr_hz": 40.0, "load_kn": 10.0},
}
XJTU_CR_KN = 12.82  # LDK UER204 dynamic load rating
XJTU_FAILURE_MODES = {
    "Bearing1_1": "Outer race",
    "Bearing1_2": "Outer race",
    "Bearing1_3": "Outer race",
    "Bearing1_4": "Cage",
    "Bearing1_5": "Inner+Outer",
    "Bearing2_1": "Inner race",
    "Bearing2_2": "Outer race",
    "Bearing2_3": "Cage",
    "Bearing2_4": "Outer race",
    "Bearing2_5": "Outer race",
    "Bearing3_1": "Outer race",
    "Bearing3_2": "Inner+Ball+Cage+Outer",
    "Bearing3_3": "Inner race",
    "Bearing3_4": "Inner race",
    "Bearing3_5": "Outer race",
}

PRONOSTIA_CONDITIONS = {
    "1": {"rpm": 1800.0, "fr_hz": 30.0, "load_kn": 4.0},
    "2": {"rpm": 1650.0, "fr_hz": 27.5, "load_kn": 4.2},
    "3": {"rpm": 1500.0, "fr_hz": 25.0, "load_kn": 5.0},
}
PRONOSTIA_CR_KN = 4.0  # NSK 6804DD dynamic load rating


def _num_key(path):
    """Extract numeric index from filename for chronological sorting."""
    m = re.findall(r"\d+", os.path.basename(path))
    return int(m[-1]) if m else 0


def _downsample(arr, max_pts=200):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n == 0:
        return []
    if n <= max_pts:
        return [round(float(v), 6) for v in arr]
    idx = np.linspace(0, n - 1, max_pts, dtype=int)
    return [round(float(arr[i]), 6) for i in idx]


def _signal_stats(x):
    """Compute RMS and Fisher-Pearson kurtosis (normal=3.0) of a 1D signal."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0, 3.0
    rms = float(np.sqrt(np.mean(x * x)))
    xc = x - np.mean(x)
    m2 = float(np.mean(xc * xc))
    if m2 <= 1e-24:
        return rms, 3.0
    m4 = float(np.mean((xc * xc) ** 2))
    return rms, float(m4 / (m2 * m2))


def _compute_fpt(rms_arr):
    """First Predicting Time (FPT) using healthy baseline median + 3*max(1.4826*MAD, std)."""
    rms_arr = np.asarray(rms_arr, dtype=float)
    n = len(rms_arr)
    if n < 4:
        return 0, float(np.median(rms_arr)) if n else 0.0, 0.0
    base_n = min(n, max(10, int(0.15 * n)))
    base = rms_arr[:base_n]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    sd = float(np.std(base))
    scale = max(1.4826 * mad, sd, 1e-9)
    thresh = med + 3.0 * scale

    start = base_n if base_n < n - 3 else 1
    fpt_idx = None
    for i in range(start, n - 2):
        if rms_arr[i] > thresh and rms_arr[i + 1] > thresh and rms_arr[i + 2] > thresh:
            fpt_idx = i
            break
    if fpt_idx is None:
        for i in range(start, n):
            if rms_arr[i] > thresh:
                fpt_idx = i
                break
    if fpt_idx is None:
        fpt_idx = max(0, int(0.8 * n))
    return int(fpt_idx), med, float(thresh)


def _summarize_life(rms_arr, kurt_arr, fr_hz, dt_sec, sample_indices=None, total_files=None):
    """Summarize life metrics from RMS/kurtosis arrays."""
    rms_arr = np.asarray(rms_arr, dtype=float)
    kurt_arr = np.asarray(kurt_arr, dtype=float)
    n_obs = int(total_files) if total_files is not None else len(rms_arr)
    fpt_arr_idx, rms_healthy, thresh = _compute_fpt(rms_arr)
    if sample_indices is not None and len(sample_indices) == len(rms_arr):
        fpt_file_idx = int(sample_indices[fpt_arr_idx])
    else:
        fpt_file_idx = int(fpt_arr_idx)

    life_sec = float(n_obs * dt_sec)
    init_sec = float((fpt_file_idx + 1) * dt_sec)
    n_fail = float(fr_hz * life_sec)
    n_init = float(fr_hz * init_sec)
    rms_life_mean = float(np.mean(rms_arr))
    vib_eq_m3 = float(np.mean(rms_arr ** 3) ** (1.0 / 3.0))
    return {
        "n_files": n_obs,
        "n_sampled": int(len(rms_arr)),
        "life_sec": round(life_sec, 2),
        "life_min": round(life_sec / 60.0, 2),
        "N_fail": round(n_fail, 2),
        "fpt_idx": fpt_file_idx,
        "init_sec": round(init_sec, 2),
        "N_init": round(n_init, 2),
        "rul_ratio": round(max(0.0, 1.0 - (fpt_file_idx + 1) / max(1, n_obs)), 4),
        "rms_healthy": round(rms_healthy, 6),
        "rms_threshold": round(thresh, 6),
        "rms_life_mean": round(rms_life_mean, 6),
        "rms_max": round(float(np.max(rms_arr)), 6),
        "vib_eq_m3": round(vib_eq_m3, 6),
        "rms_series": _downsample(rms_arr, 200),
        "kurt_series": _downsample(kurt_arr, 200),
    }


def _xjtu_worker(fpath):
    arr = pd.read_csv(fpath, usecols=[0], engine="c").to_numpy(dtype=np.float64).ravel()
    return _signal_stats(arr)


def extract_xjtu():
    root = os.path.join(DATASETS_DIR, "XJTU-SY", "XJTU-SY_Bearing_Datasets")
    if not os.path.isdir(root):
        root = os.path.join(DATASETS_DIR, "XJTU-SY")
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        for cond, meta in XJTU_CONDITIONS.items():
            cond_dir = os.path.join(root, cond)
            if not os.path.isdir(cond_dir):
                continue
            for bearing in sorted(os.listdir(cond_dir)):
                bdir = os.path.join(cond_dir, bearing)
                if not os.path.isdir(bdir):
                    continue
                files = sorted(glob.glob(os.path.join(bdir, "*.csv")), key=_num_key)
                if not files:
                    continue
                stats = list(pool.map(_xjtu_worker, files, chunksize=32))
                rms_arr = [s[0] for s in stats]
                kurt_arr = [s[1] for s in stats]
                summary = _summarize_life(rms_arr, kurt_arr, meta["fr_hz"], 60.0)
                summary.update({
                    "dataset": "XJTU-SY",
                    "condition": cond,
                    "bearing": bearing,
                    "rpm": meta["rpm"],
                    "fr_hz": meta["fr_hz"],
                    "load_kn": meta["load_kn"],
                    "Cr_kn": XJTU_CR_KN,
                    "load_ratio": round(meta["load_kn"] / XJTU_CR_KN, 4),
                    "failure_mode": XJTU_FAILURE_MODES.get(bearing, "Unknown"),
                    "censored": False,
                })
                records.append(summary)
                print(
                    f"[XJTU] {cond}/{bearing}: {len(files)} files, N_fail={summary['N_fail']:.2e}, "
                    f"fpt={summary['fpt_idx']}, mode={summary['failure_mode']}",
                    flush=True,
                )
    return records


def _pronostia_worker(args):
    fpath, sep, has_header = args
    skip = 1 if has_header else 0
    df = pd.read_csv(fpath, sep=sep, header=None, skiprows=skip, engine="c")
    col = 4 if df.shape[1] >= 5 else df.shape[1] - 1
    arr = pd.to_numeric(df.iloc[:, col], errors="coerce").to_numpy(dtype=np.float64)
    return _signal_stats(arr)


def _detect_pronostia_fmt(fpath):
    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip()
    sep = ";" if ";" in first_line else ","
    parts = first_line.split(sep)
    has_header = False
    try:
        float(parts[-2])
    except Exception:
        has_header = True
    return sep, has_header


def extract_pronostia():
    base = os.path.join(DATASETS_DIR, "PRONOSTIA_PHM2012", "ieee-phm-2012-data-challenge-dataset")
    if not os.path.isdir(base):
        base = os.path.join(DATASETS_DIR, "PRONOSTIA_PHM2012")
    split_map = {}
    for entry in os.listdir(base):
        full = os.path.join(base, entry)
        if not os.path.isdir(full):
            continue
        low = entry.lower()
        if "learning" in low:
            split_map[entry] = False
        elif "full_test" in low or low == "test_set":
            split_map[entry] = True

    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        for split_dir, censored in sorted(split_map.items()):
            sroot = os.path.join(base, split_dir)
            for bearing in sorted(os.listdir(sroot)):
                bdir = os.path.join(sroot, bearing)
                if not os.path.isdir(bdir):
                    continue
                files = sorted(glob.glob(os.path.join(bdir, "acc_*.csv")), key=_num_key)
                if not files:
                    continue
                sep, has_header = _detect_pronostia_fmt(files[0])
                tasks = [(f, sep, has_header) for f in files]
                stats = list(pool.map(_pronostia_worker, tasks, chunksize=64))
                rms_arr = [s[0] for s in stats]
                kurt_arr = [s[1] for s in stats]
                cond_id = re.search(r"Bearing(\d+)_", bearing)
                cid = cond_id.group(1) if cond_id else "1"
                meta = PRONOSTIA_CONDITIONS[cid]
                summary = _summarize_life(rms_arr, kurt_arr, meta["fr_hz"], 10.0)
                summary.update({
                    "dataset": "PRONOSTIA_PHM2012",
                    "split": split_dir,
                    "condition": f"Cond{cid} ({int(meta['rpm'])}rpm, {meta['load_kn']}kN)",
                    "bearing": bearing,
                    "rpm": meta["rpm"],
                    "fr_hz": meta["fr_hz"],
                    "load_kn": meta["load_kn"],
                    "Cr_kn": PRONOSTIA_CR_KN,
                    "load_ratio": round(meta["load_kn"] / PRONOSTIA_CR_KN, 4),
                    "censored": bool(censored),
                })
                records.append(summary)
                print(
                    f"[PRONOSTIA] {split_dir}/{bearing}: {len(files)} files (sep={sep!r}), "
                    f"N_obs={summary['N_fail']:.2e}, censored={censored}",
                    flush=True,
                )
    return records


def extract_ims():
    import h5py

    idx_path = os.path.join(DATASETS_DIR, "IMS", "ims_index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        ims_idx = json.load(f)
    h5_path = ims_idx.get("h5_path", os.path.join(DATASETS_DIR, "IMS", "RM_004_IMS.h5"))

    sets_raw = ims_idx["sets"]
    if isinstance(sets_raw, dict):
        set_items = []
        for name, info in sets_raw.items():
            d = dict(info)
            d.setdefault("name", name)
            set_items.append(d)
    else:
        set_items = list(sets_raw)

    records = []
    with h5py.File(h5_path, "r") as hf:
        all_keys = sorted(hf.keys(), key=lambda k: int(k))
        int_keys = np.array([int(k) for k in all_keys], dtype=int)
        for sinfo in set_items:
            sname = sinfo.get("name") or sinfo.get("set")
            k0 = int(sinfo["start_key"])
            k1 = int(sinfo["end_key"])
            mask = (int_keys >= k0) & (int_keys <= k1)
            set_keys = [all_keys[i] for i in np.where(mask)[0]]
            n_total = len(set_keys)
            stride = 1 if n_total <= 2500 else max(2, n_total // 1500)
            sampled_idx = list(range(0, n_total, stride))
            if sampled_idx[-1] != n_total - 1:
                sampled_idx.append(n_total - 1)

            failed = sinfo.get("failed_bearings", {})
            # Pick one primary channel per unique failed bearing to avoid duplicate S-N points
            ch_targets = []
            seen_bearings = set()
            if isinstance(failed, dict):
                for k, v in sorted(failed.items(), key=lambda kv: int(kv[0])):
                    if isinstance(v, dict):
                        bname = v.get("bearing", f"ch{k}")
                        if bname in seen_bearings:
                            continue
                        seen_bearings.add(bname)
                        desc = f"{bname} ({v.get('fault_mode', '')})".strip()
                    else:
                        desc = str(v)
                    ch_targets.append((int(k), desc))
            elif isinstance(failed, list):
                for item in failed:
                    ch_targets.append((int(item["channel"]), str(item.get("description", item))))

            rpm = float(sinfo.get("rpm", 2000.0))
            fr_hz = rpm / 60.0
            dt_sec = float(sinfo.get("interval_s", 600.0))
            load_kn = float(sinfo.get("load_kn", 26.69))
            cr_kn = float(sinfo.get("Cr_kn", 39.8))

            # Read each sampled snapshot once and compute stats for all target channels
            ch_rms = {ch: [] for ch, _ in ch_targets}
            ch_kurt = {ch: [] for ch, _ in ch_targets}
            for si in sampled_idx:
                arr = np.asarray(hf[set_keys[si]], dtype=np.float64)
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                for ch, _ in ch_targets:
                    r, k = _signal_stats(arr[:, ch])
                    ch_rms[ch].append(r)
                    ch_kurt[ch].append(k)

            for ch, desc in ch_targets:
                summary = _summarize_life(
                    ch_rms[ch], ch_kurt[ch], fr_hz, dt_sec,
                    sample_indices=sampled_idx, total_files=n_total
                )
                summary.update({
                    "dataset": "IMS",
                    "test_set": sname,
                    "channel": ch,
                    "bearing": f"{sname}_ch{ch}",
                    "failure_desc": desc,
                    "rpm": rpm,
                    "fr_hz": round(fr_hz, 4),
                    "load_kn": load_kn,
                    "Cr_kn": cr_kn,
                    "load_ratio": round(load_kn / cr_kn, 4),
                    "censored": False,
                })
                records.append(summary)
                print(
                    f"[IMS] {sname} ch{ch} ({desc}): {n_total} snaps (stride={stride}), "
                    f"N_fail={summary['N_fail']:.2e}, fpt={summary['fpt_idx']}",
                    flush=True,
                )
    return records


def _parse_tim(path):
    """MTS RPC III .tim parser matching app.py."""
    with open(path, "rb") as f:
        data = f.read()
    hdr = data[:7680]
    cells = [hdr[i:i + 32].split(b"\x00")[0].decode("latin1") for i in range(0, 7680, 32)]
    d = {}
    for k, v in zip(cells[0::2], cells[1::2]):
        if k:
            d[k] = v
    dt = float(d["DELTA_T"])
    frames = int(d["FRAMES"])
    pts = int(d["PTS_PER_FRAME"])
    chans, i = [], 1
    while True:
        m = d.get(f"MAP.CHAN_{i}")
        if not m:
            break
        chans.append(m)
        i += 1
    fl = np.frombuffer(data, dtype="<f4", offset=7680)
    arr = np.asarray(fl, dtype=np.float64).reshape(frames, pts, len(chans))
    return 1.0 / dt, chans, arr[:, :, 0].ravel()


def _turning_points(x):
    """Extract sequence of local peaks and valleys (preserving endpoints)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 3:
        return x
    # Remove consecutive duplicate values
    keep = np.concatenate(([True], np.diff(x) != 0))
    x = x[keep]
    if len(x) < 3:
        return x
    dx = np.diff(x)
    tp_mask = np.zeros(len(x), dtype=bool)
    tp_mask[0] = True
    tp_mask[-1] = True
    tp_mask[1:-1] = (dx[:-1] * dx[1:]) < 0
    return x[tp_mask]


def rainflow_astm_4pt(x):
    """Exact ASTM E1049-85 4-point rainflow cycle counting on 1D series.

    Returns (amplitudes, counts) where counts are 1.0 for full cycles and 0.5 for residuals.
    """
    tp = _turning_points(x)
    if len(tp) < 2:
        return np.array([], dtype=float), np.array([], dtype=float)
    stack = []
    amps = []
    cnts = []
    for p in tp:
        stack.append(float(p))
        while len(stack) >= 4:
            d0 = abs(stack[-4] - stack[-3])
            d1 = abs(stack[-3] - stack[-2])
            d2 = abs(stack[-2] - stack[-1])
            if d1 <= d0 and d1 <= d2:
                amps.append(0.5 * d1)
                cnts.append(1.0)
                del stack[-3:-1]
            else:
                break
    for i in range(len(stack) - 1):
        rng = abs(stack[i + 1] - stack[i])
        if rng > 0:
            amps.append(0.5 * rng)
            cnts.append(0.5)
    return np.asarray(amps, dtype=float), np.asarray(cnts, dtype=float)


def _pseudo_damage(amps, cnts, m):
    if len(amps) == 0:
        return 0.0
    return float(np.sum(cnts * (amps ** m)))


def compute_fds(x, sr_hz, freqs_hz, zeta=0.05):
    """Compute Fatigue Damage Spectrum (SDOF pseudo-acceleration response + rainflow) for m=3 and m=5."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if n < 32:
        return [0.0] * len(freqs_hz), [0.0] * len(freqs_hz)
    X = np.fft.rfft(x)
    omega = 2.0 * math.pi * np.fft.rfftfreq(n, d=1.0 / sr_hz)
    w2 = omega * omega
    fds_m3 = []
    fds_m5 = []
    for fn in freqs_hz:
        wn = 2.0 * math.pi * fn
        wn2 = wn * wn
        H = -wn2 / ((wn2 - w2) + 2j * zeta * wn * omega)
        resp = np.fft.irfft(X * H, n=n)
        amps, cnts = rainflow_astm_4pt(resp)
        fds_m3.append(_pseudo_damage(amps, cnts, 3.0))
        fds_m5.append(_pseudo_damage(amps, cnts, 5.0))
    return fds_m3, fds_m5


def extract_panbo():
    pdir = os.path.join(DATASETS_DIR, "PANBO")
    fds_freqs = np.geomspace(5.0, 200.0, 20)
    records = []

    tim_files = sorted(glob.glob(os.path.join(pdir, "*.tim")))
    imu_files = sorted(glob.glob(os.path.join(pdir, "imu_*.csv")))

    for fpath in tim_files:
        sr_hz, chans, y = _parse_tim(fpath)
        y = np.asarray(y, dtype=np.float64)
        y = y[np.isfinite(y)]
        yc = y - np.mean(y)
        amps, cnts = rainflow_astm_4pt(yc)
        dur = len(yc) / sr_hz
        d3 = _pseudo_damage(amps, cnts, 3.0)
        d5 = _pseudo_damage(amps, cnts, 5.0)
        d8 = _pseudo_damage(amps, cnts, 8.0)
        fds3, fds5 = compute_fds(yc, sr_hz, fds_freqs, zeta=0.05)
        rms, kurt = _signal_stats(yc)
        records.append({
            "file": os.path.basename(fpath),
            "label": os.path.basename(fpath)[:-4].replace("_DRV_FIN_RSP_REF_ext", ""),
            "kind": "tim",
            "channel": chans[0] if chans else "ch0",
            "sr_hz": round(float(sr_hz), 2),
            "n_samples": int(len(yc)),
            "duration_s": round(float(dur), 3),
            "rms": round(rms, 6),
            "peak": round(float(np.max(np.abs(yc))), 6),
            "kurtosis": round(kurt, 4),
            "n_cycles": round(float(np.sum(cnts)), 1),
            "D_m3": d3,
            "D_m5": d5,
            "D_m8": d8,
            "D_rate_m3": d3 / max(dur, 1e-6),
            "D_rate_m5": d5 / max(dur, 1e-6),
            "fds_m3": fds3,
            "fds_m5": fds5,
        })

    for fpath in imu_files:
        df = pd.read_csv(fpath, nrows=60000)
        col = next((c for c in ["raw_ax", "raw_ay", "raw_az", "raw_gx", "raw_gy", "raw_gz"] if c in df.columns), None)
        if col is None:
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            col = num_cols[0]
        y = df[col].dropna().to_numpy(dtype=np.float64)
        yc = y - np.mean(y)
        sr_hz = 1000.0
        dur = len(yc) / sr_hz
        amps, cnts = rainflow_astm_4pt(yc)
        d3 = _pseudo_damage(amps, cnts, 3.0)
        d5 = _pseudo_damage(amps, cnts, 5.0)
        d8 = _pseudo_damage(amps, cnts, 8.0)
        fds3, fds5 = compute_fds(yc, sr_hz, fds_freqs, zeta=0.05)
        rms, kurt = _signal_stats(yc)
        records.append({
            "file": os.path.basename(fpath),
            "label": os.path.basename(fpath)[:-4],
            "kind": "imu",
            "channel": col,
            "sr_hz": sr_hz,
            "n_samples": int(len(yc)),
            "duration_s": round(float(dur), 3),
            "rms": round(rms, 6),
            "peak": round(float(np.max(np.abs(yc))), 6),
            "kurtosis": round(kurt, 4),
            "n_cycles": round(float(np.sum(cnts)), 1),
            "D_m3": d3,
            "D_m5": d5,
            "D_m8": d8,
            "D_rate_m3": d3 / max(dur, 1e-6),
            "D_rate_m5": d5 / max(dur, 1e-6),
            "fds_m3": fds3,
            "fds_m5": fds5,
        })

    print(f"[PANBO] extracted {len(tim_files)} .tim + {len(imu_files)} imu csv", flush=True)
    return {"fds_freqs_hz": [round(float(f), 4) for f in fds_freqs], "records": records}


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "xjtu": extract_xjtu(),
        "pronostia": extract_pronostia(),
        "ims": extract_ims(),
        "panbo": extract_panbo(),
    }
    payload["elapsed_s"] = round(time.time() - t0, 2)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"DONE -> {OUT_JSON} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
