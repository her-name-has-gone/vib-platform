#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real-time IMU UDP/WS/Replay receiver, 5-band wavelet & FFT analyzer,
cross-domain 1 kHz life fingerprint matcher, and ASTM rainflow S-N Miner RUL engine.
"""
import asyncio
from collections import deque
import json
import math
import os
import struct
import time
import numpy as np

from scripts.build_life_fingerprints import (
    WAVELET_BANDS_HZ,
    extract_window_fingerprint,
    fingerprint_to_vec,
)
from sn_analysis.extract_sn_data import rainflow_astm_4pt

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPLAY_PATH = os.path.join(BASE, "sample_data", "imu_table_taps.jsonl")
DEFAULT_FP_PATH = os.path.join(BASE, "sample_data", "life_fingerprints_1khz.json")

SN_PRESETS = {
    "bearing_ball": {"name": "滚动球轴承 (ISO 281)", "m": 3.0, "C": 1.5e7},
    "bearing_roller": {"name": "滚动滚子轴承", "m": 3.33, "C": 2.0e7},
    "steel_weld": {"name": "钢结构 / 焊点", "m": 5.0, "C": 5.0e6},
    "aluminum": {"name": "铝合金结构件", "m": 7.0, "C": 1.0e6},
}


def parse_imu_udp_v2(buf: bytes):
    """Parse starai-dashboard binary UDP v2 packet (Header 24B + Payload + Footer 2B).

    Supports:
      - packet_type 2 (ESP32 Z-axis, 2B/sample, e.g. UDP 3333, 70 bytes total for 20 samples)
      - packet_type 3 (3-axis accel, 6B/sample, UDP 2001)
      - packet_type 4 (6-axis accel+gyro, 12B/sample, UDP 2001)
    """
    if not isinstance(buf, (bytes, bytearray)) or len(buf) < 26:
        return None
    if buf[0] != 0xA5 or buf[1] != 0x5A or buf[2] != 2:
        return None
    packet_type = buf[3]
    payload_len = struct.unpack_from("<H", buf, 4)[0]
    if len(buf) != 24 + payload_len + 2:
        return None
    flags = struct.unpack_from("<H", buf, 24 + payload_len)[0]
    if (flags & 0xFFFC) != 0:
        return None
    time_quality = flags & 0x0003
    if time_quality == 3:
        return None
    utc_us = struct.unpack_from("<Q", buf, 16)[0]
    if time_quality == 0 and utc_us != 0:
        return None
    sample_size = 2 if packet_type == 2 else 6 if packet_type == 3 else 12 if packet_type == 4 else 0
    if sample_size == 0 or payload_len < 4 + sample_size or (payload_len - 4) % sample_size != 0:
        return None
    reserved = struct.unpack_from("<H", buf, 26)[0]
    if reserved != 0:
        return None

    mac = ":".join(f"{b:02X}" for b in buf[6:12])
    seq = struct.unpack_from("<I", buf, 12)[0]
    count = (payload_len - 4) // sample_size
    offset = 28
    samples_xyz = []
    raw_z = []
    gyro_xyz = []
    for _ in range(count):
        if packet_type == 2:
            z = struct.unpack_from("<h", buf, offset)[0]
            raw_z.append(z)
            samples_xyz.append((0, 0, z))
            offset += 2
        elif packet_type == 3:
            x, y, z = struct.unpack_from("<hhh", buf, offset)
            raw_z.append(z)
            samples_xyz.append((x, y, z))
            offset += 6
        else:
            ax, ay, az, gx, gy, gz = struct.unpack_from("<hhhhhh", buf, offset)
            raw_z.append(az)
            samples_xyz.append((ax, ay, az))
            gyro_xyz.append((gx, gy, gz))
            offset += 12

    return {
        "device_id": mac,
        "packet_type": packet_type,
        "seq": seq,
        "utc_us": str(utc_us),
        "time_quality": time_quality,
        "raw_z": raw_z,
        "samples_xyz": samples_xyz,
        "gyro_xyz": gyro_xyz if gyro_xyz else None,
    }


class _UdpProtocol(asyncio.DatagramProtocol):
    def __init__(self, hub, port: int):
        self.hub = hub
        self.port = port

    def datagram_received(self, data, addr):
        self.hub.on_udp_datagram(data, addr, self.port)


class ImuHub:
    """Central async hub for IMU ingestion, DSP analysis, matching, and WebSocket broadcast."""

    def __init__(self):
        self.mode = "replay" if os.environ.get("IMU_AUTO_REPLAY", "1") == "1" else "udp"
        self.replay_speed = 1.0
        self.paused = False
        self.ws_bridge_url = ""
        self.full_scale_g = 24.0
        self.sn_preset = "bearing_ball"
        self.sn_m = SN_PRESETS["bearing_ball"]["m"]
        self.sn_C = SN_PRESETS["bearing_ball"]["C"]
        self.selected_device = ""

        self.devices = {}
        self.clients = set()
        self.udp_ports = {}
        self.fingerprints = self._load_fingerprints()

        self._loop = None
        self._tasks = []
        self._transports = []
        self._running = False
        self._last_analysis = None

    def _load_fingerprints(self):
        if os.path.isfile(DEFAULT_FP_PATH):
            with open(DEFAULT_FP_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Precompute matching vectors
            for b in data.get("bearings", []):
                for st in b.get("stages", []):
                    st["_vec"] = fingerprint_to_vec(st)
            return data
        return {"version": 1, "source": "empty", "wavelet_bands_hz": WAVELET_BANDS_HZ, "bearings": []}

    def _get_or_create_dev(self, device_id: str, position: str = ""):
        dev = self.devices.get(device_id)
        if dev is None:
            dev = {
                "device_id": device_id,
                "position": position or device_id[-5:],
                "packet_type": 2,
                "valid_packets": 0,
                "seq_anomalies": 0,
                "prev_seq": None,
                "last_at": 0.0,
                "ticks": deque(maxlen=400),
                "ring_g": deque(maxlen=10000),
                "wave_pending": deque(maxlen=2000),
                "damage_pending": [],
                "baseline_rms": None,
                "baseline_peak": None,
                "baseline_wavelet": None,
                "baseline_d_rate": None,
                "cum_damage": 0.0,
                "d_rate_ema": 0.0,
                "history": deque(maxlen=60),
            }
            self.devices[device_id] = dev
            if not self.selected_device:
                self.selected_device = device_id
        elif position and (not dev["position"] or dev["position"] == device_id[-5:]):
            dev["position"] = position
        return dev

    def ingest_samples(self, device_id: str, raw_z, seq: int = None, packet_type: int = 2,
                       position: str = "", source_kind: str = "udp"):
        """Ingest one packet of raw int16 Z samples into device buffers."""
        now = time.time()
        dev = self._get_or_create_dev(device_id, position=position)
        if seq is not None:
            if dev["prev_seq"] is not None and seq != ((dev["prev_seq"] + 1) & 0xFFFFFFFF):
                dev["seq_anomalies"] += 1
            dev["prev_seq"] = seq
        dev["valid_packets"] += 1
        dev["packet_type"] = packet_type
        dev["last_at"] = now
        dev["ticks"].append((now, len(raw_z)))

        scale = self.full_scale_g / 32768.0
        g_vals = [float(v) * scale for v in raw_z]
        dev["ring_g"].extend(g_vals)
        dev["wave_pending"].extend(g_vals)
        dev["damage_pending"].extend(g_vals)
        if len(dev["damage_pending"]) > 5000:
            del dev["damage_pending"][:-2000]
        self._last_source_kind = source_kind

    def on_udp_datagram(self, data: bytes, addr, port: int):
        if self.mode != "udp":
            return
        pkt = parse_imu_udp_v2(data)
        if not pkt:
            return
        self.ingest_samples(
            pkt["device_id"],
            pkt["raw_z"],
            seq=pkt["seq"],
            packet_type=pkt["packet_type"],
            source_kind="udp",
        )

    def _compute_hz(self, dev, now: float) -> float:
        cut = now - 2.0
        total = sum(n for t, n in dev["ticks"] if t >= cut)
        return round(total / 2.0, 1)

    def device_summaries(self):
        now = time.time()
        out = []
        for did, dev in self.devices.items():
            out.append({
                "device_id": did,
                "position": dev["position"],
                "online": (now - dev["last_at"]) < 2.5,
                "sample_hz": self._compute_hz(dev, now),
                "valid_packets": dev["valid_packets"],
                "seq_anomalies": dev["seq_anomalies"],
                "buffer_n": len(dev["ring_g"]),
                "calibrated": dev["baseline_rms"] is not None,
            })
        return out

    def calibrate(self, device_id: str = ""):
        did = device_id or self.selected_device
        dev = self.devices.get(did)
        if not dev or len(dev["ring_g"]) < 256:
            return {"ok": False, "error": "缓冲样本不足，请等待 1 秒后再标定"}
        arr = np.asarray(list(dev["ring_g"])[-2048:], dtype=np.float64)
        fp = extract_window_fingerprint(arr)
        dev["baseline_rms"] = max(fp["rms"], 1e-6)
        dev["baseline_peak"] = max(fp["peak"], 1e-6)
        dev["baseline_wavelet"] = fp["wavelet_ratios"]
        xc = arr - np.mean(arr)
        amps, cnts = rainflow_astm_4pt(xc)
        dur = max(len(xc) / 1000.0, 1e-3)
        d_rate = float(np.sum(cnts * (amps ** self.sn_m))) / self.sn_C / dur if len(amps) else 1e-12
        dev["baseline_d_rate"] = max(d_rate, 1e-12)
        return {
            "ok": True,
            "device_id": did,
            "baseline_rms": dev["baseline_rms"],
            "baseline_peak": dev["baseline_peak"],
            "baseline_wavelet": dev["baseline_wavelet"],
        }

    def reset_damage(self, device_id: str = ""):
        did = device_id or self.selected_device
        dev = self.devices.get(did)
        if dev:
            dev["cum_damage"] = 0.0
            dev["d_rate_ema"] = 0.0
            dev["history"].clear()
        return {"ok": True, "device_id": did}

    def match_fingerprints(self, fp):
        """Match 12-dim IMU fingerprint against 1 kHz life reference library."""
        q_vec = fingerprint_to_vec(fp)
        q_norm = float(np.linalg.norm(q_vec)) or 1.0
        bearings = self.fingerprints.get("bearings", [])
        ranked = []
        for b in bearings:
            best_stage = None
            best_sim = -1.0
            for st in b.get("stages", []):
                r_vec = st.get("_vec")
                if r_vec is None:
                    r_vec = fingerprint_to_vec(st)
                    st["_vec"] = r_vec
                r_norm = float(np.linalg.norm(r_vec)) or 1.0
                cos_sim = float(np.dot(q_vec, r_vec) / (q_norm * r_norm))
                dist2 = float(np.sum((q_vec - r_vec) ** 2))
                sim = 0.65 * max(0.0, cos_sim) + 0.35 * math.exp(-0.12 * dist2)
                if sim > best_sim:
                    best_sim = sim
                    best_stage = st
            if best_stage is not None:
                ranked.append({
                    "id": b["id"],
                    "dataset": b["dataset"],
                    "bearing": b["bearing"],
                    "condition": b["condition"],
                    "fault_mode": b["fault_mode"],
                    "total_life_hours": b["total_life_hours"],
                    "matched_progress_pct": best_stage["progress_pct"],
                    "matched_tau": best_stage["tau"],
                    "similarity": round(best_sim, 4),
                    "est_rul_hours": round(b["total_life_hours"] * max(0.0, 1.0 - best_stage["tau"]), 2),
                })

        ranked.sort(key=lambda r: -r["similarity"])
        top3 = ranked[:3]
        if not top3:
            return {"matches": [], "rul_sim_hours": 0.0, "health_pct": 100.0, "curve": None}

        ws = np.array([max(1e-4, m["similarity"]) ** 2 for m in top3], dtype=np.float64)
        ws /= np.sum(ws)
        taus = np.array([m["matched_tau"] for m in top3], dtype=np.float64)
        ruls = np.array([m["est_rul_hours"] for m in top3], dtype=np.float64)
        rul_weighted = float(np.sum(ws * ruls))
        tau_weighted = float(np.sum(ws * taus))

        top1_id = top3[0]["id"]
        top1_b = next(b for b in bearings if b["id"] == top1_id)
        curve = {
            "bearing_label": f"{top1_b['dataset']} · {top1_b['bearing']}",
            "fault_mode": top1_b["fault_mode"],
            "progress_pct": [st["progress_pct"] for st in top1_b["stages"]],
            "rms_ratio": [st["rms_ratio"] for st in top1_b["stages"]],
            "kurtosis": [st["kurtosis"] for st in top1_b["stages"]],
            "matched_progress_pct": top3[0]["matched_progress_pct"],
            "matched_rms_ratio": round(fp["rms_ratio"], 3),
        }
        return {
            "matches": top3,
            "rul_sim_hours": round(rul_weighted, 2),
            "rul_sim_p10_hours": round(float(np.min(ruls)), 2),
            "rul_sim_p90_hours": round(float(np.max(ruls)), 2),
            "health_pct": round(max(0.0, (1.0 - tau_weighted) * 100.0), 1),
            "curve": curve,
        }

    def analyze_device(self, device_id: str = ""):
        did = device_id or self.selected_device
        dev = self.devices.get(did)
        if not dev or len(dev["ring_g"]) < 256:
            return None

        now = time.time()
        win = np.asarray(list(dev["ring_g"])[-2048:], dtype=np.float64)
        if dev["baseline_rms"] is None and len(dev["ring_g"]) >= 1000:
            fp0 = extract_window_fingerprint(win)
            dev["baseline_rms"] = max(fp0["rms"], 1e-6)
            dev["baseline_peak"] = max(fp0["peak"], 1e-6)
            dev["baseline_wavelet"] = fp0["wavelet_ratios"]

        fp = extract_window_fingerprint(win, baseline_rms=dev["baseline_rms"], baseline_peak=dev["baseline_peak"])

        # FFT amplitude spectrum (0-500 Hz, downsampled to 128 bins)
        xc = win - np.mean(win)
        fft_mag = np.abs(np.fft.rfft(xc * np.hanning(len(xc)))) * (2.0 / len(xc))
        fft_freqs = np.fft.rfftfreq(len(xc), d=1.0 / 1000.0)
        bins = np.linspace(0, len(fft_freqs) - 1, 128, dtype=int)
        fft_f = [round(float(fft_freqs[i]), 1) for i in bins]
        fft_a = [round(float(fft_mag[i]), 5) for i in bins]

        # Non-overlapping rainflow damage update
        chunk = dev["damage_pending"]
        d_rate_inst = dev["d_rate_ema"]
        if len(chunk) >= 500:
            arr_dmg = np.asarray(chunk, dtype=np.float64)
            dev["damage_pending"] = []
            arr_dmg_c = arr_dmg - np.mean(arr_dmg)
            amps, cnts = rainflow_astm_4pt(arr_dmg_c)
            dt_s = max(len(arr_dmg_c) / 1000.0, 1e-3)
            delta_d = float(np.sum(cnts * (amps ** self.sn_m))) / self.sn_C if len(amps) else 0.0
            d_rate_inst = delta_d / dt_s
            dev["cum_damage"] = min(1.0, dev["cum_damage"] + delta_d)
            if dev["baseline_d_rate"] is None:
                dev["baseline_d_rate"] = max(d_rate_inst, 1e-12)
            dev["d_rate_ema"] = d_rate_inst if dev["d_rate_ema"] == 0.0 else (0.35 * d_rate_inst + 0.65 * dev["d_rate_ema"])

        d_rate_use = max(dev["d_rate_ema"], d_rate_inst, 1e-15)
        base_dr = max(dev["baseline_d_rate"] or d_rate_use, 1e-12)
        severity_ratio = d_rate_inst / base_dr
        rul_sn_hours = max(0.0, (1.0 - dev["cum_damage"]) / d_rate_use) / 3600.0

        dev["history"].append({
            "t": time.strftime("%H:%M:%S"),
            "d_rate": float(d_rate_inst),
            "cum_d_pct": round(dev["cum_damage"] * 100.0, 6),
            "rms": fp["rms"],
            "kurt": fp["kurtosis"],
        })

        match_res = self.match_fingerprints(fp)
        payload = {
            "type": "analysis",
            "timestamp": now,
            "device_id": did,
            "position": dev["position"],
            "sample_hz": self._compute_hz(dev, now),
            "fingerprint": fp,
            "wavelet_bands_hz": self.fingerprints.get("wavelet_bands_hz", WAVELET_BANDS_HZ),
            "baseline_wavelet": dev["baseline_wavelet"] or fp["wavelet_ratios"],
            "fft": {"freqs": fft_f, "amps": fft_a},
            "sn": {
                "preset": self.sn_preset,
                "preset_name": SN_PRESETS.get(self.sn_preset, {}).get("name", "自定义"),
                "m": self.sn_m,
                "C": self.sn_C,
                "cum_damage_pct": round(dev["cum_damage"] * 100.0, 6),
                "d_rate_inst": d_rate_inst,
                "d_rate_ema": dev["d_rate_ema"],
                "severity_ratio": round(severity_ratio, 2),
                "rul_sn_hours": round(rul_sn_hours, 2),
                "history": list(dev["history"]),
            },
            "match": match_res,
            "fp_source": self.fingerprints.get("source", "local_sample"),
        }
        self._last_analysis = payload
        return payload

    async def _broadcast(self, obj: dict):
        if not self.clients:
            return
        msg = json.dumps(obj, ensure_ascii=False)
        dead = []
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send_text(msg), timeout=1.0)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def _replay_loop(self):
        """Loop over sample_data/imu_table_taps.jsonl at 1,000 Hz real-time pacing."""
        if not os.path.isfile(DEFAULT_REPLAY_PATH):
            return
        while self._running:
            if self.mode != "replay" or self.paused:
                await asyncio.sleep(0.1)
                continue
            positions = {}
            rec_t0 = None
            wall_t0 = None
            with open(DEFAULT_REPLAY_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    if not self._running or self.mode != "replay":
                        break
                    while self.paused and self._running and self.mode == "replay":
                        await asyncio.sleep(0.1)
                        rec_t0 = None
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if rec.get("kind") == "session":
                        for short_mac, pos in (rec.get("positions") or {}).items():
                            positions[short_mac] = pos
                        rec_t0 = None
                        continue
                    if rec.get("kind") != "packet":
                        continue

                    ts_ms = rec.get("receivedAt")
                    if isinstance(ts_ms, (int, float)):
                        if rec_t0 is None:
                            rec_t0 = ts_ms
                            wall_t0 = time.monotonic()
                        else:
                            target_dt = max(0.0, (ts_ms - rec_t0) / 1000.0) / max(0.25, self.replay_speed)
                            wait_s = (wall_t0 + target_dt) - time.monotonic()
                            if wait_s > 0.005:
                                await asyncio.sleep(min(wait_s, 0.2))
                            elif wait_s < -0.5:
                                rec_t0 = ts_ms
                                wall_t0 = time.monotonic()

                    did = rec.get("deviceId", "UNKNOWN")
                    pos = rec.get("position") or positions.get(did[-5:], "")
                    self.ingest_samples(
                        did,
                        rec.get("az", []),
                        seq=rec.get("seq"),
                        packet_type=2,
                        position=pos,
                        source_kind="replay",
                    )

    async def _ws_bridge_loop(self):
        """Optional WebSocket bridge client to subscribe to starai-dashboard /api/v1/esp-z."""
        while self._running:
            if self.mode != "ws_bridge" or not self.ws_bridge_url:
                await asyncio.sleep(0.3)
                continue
            try:
                import websockets
                async with websockets.connect(self.ws_bridge_url, open_timeout=4) as ws:
                    async for raw_msg in ws:
                        if not self._running or self.mode != "ws_bridge":
                            break
                        if self.paused:
                            continue
                        pkt = json.loads(raw_msg)
                        if "az" in pkt and "deviceId" in pkt:
                            self.ingest_samples(
                                pkt["deviceId"],
                                pkt["az"],
                                seq=pkt.get("seq"),
                                packet_type=2,
                                source_kind="ws_bridge",
                            )
            except Exception:
                await asyncio.sleep(2.0)

    async def _wave_loop(self):
        """20 Hz waveform chunk broadcaster."""
        while self._running:
            await asyncio.sleep(0.05)
            if not self.clients:
                continue
            did = self.selected_device
            dev = self.devices.get(did)
            if not dev or not dev["wave_pending"]:
                continue
            chunk = []
            while dev["wave_pending"] and len(chunk) < 250:
                chunk.append(dev["wave_pending"].popleft())
            if chunk:
                # Subtract running baseline mean for display
                arr = np.asarray(list(dev["ring_g"])[-1000:], dtype=np.float64)
                dc = float(np.mean(arr)) if len(arr) else 0.0
                chunk_ac = [round(v - dc, 5) for v in chunk]
                await self._broadcast({
                    "type": "wave",
                    "device_id": did,
                    "position": dev["position"],
                    "az_g": chunk_ac,
                    "devices": self.device_summaries(),
                    "mode": self.mode,
                    "paused": self.paused,
                })

    async def _analysis_loop(self):
        """1 Hz DSP + wavelet + matching + S-N RUL broadcaster."""
        while self._running:
            await asyncio.sleep(1.0)
            if self.paused:
                continue
            res = self.analyze_device(self.selected_device)
            if res and self.clients:
                await self._broadcast(res)

    async def start(self):
        if self._running:
            return
        self._running = True
        self._loop = asyncio.get_running_loop()

        for env_key, default_port in [("IMU_UDP_Z_PORT", 3333), ("IMU_UDP_MULTI_PORT", 2001)]:
            port = int(os.environ.get(env_key, str(default_port)))
            try:
                transport, _ = await self._loop.create_datagram_endpoint(
                    lambda p=port: _UdpProtocol(self, p),
                    local_addr=("0.0.0.0", port),
                )
                self._transports.append(transport)
                self.udp_ports[port] = "listening"
            except Exception as e:
                self.udp_ports[port] = f"error: {type(e).__name__}: {e}"

        self._tasks = [
            asyncio.create_task(self._replay_loop()),
            asyncio.create_task(self._ws_bridge_loop()),
            asyncio.create_task(self._wave_loop()),
            asyncio.create_task(self._analysis_loop()),
        ]

    async def stop(self):
        self._running = False
        for t in self._tasks:
            t.cancel()
        self._tasks.clear()
        for tr in self._transports:
            tr.close()
        self._transports.clear()
        for ws in list(self.clients):
            try:
                await ws.close()
            except Exception:
                pass
        self.clients.clear()

    def status_dict(self):
        return {
            "mode": self.mode,
            "paused": self.paused,
            "replay_speed": self.replay_speed,
            "ws_bridge_url": self.ws_bridge_url,
            "full_scale_g": self.full_scale_g,
            "sn_preset": self.sn_preset,
            "sn_m": self.sn_m,
            "sn_C": self.sn_C,
            "sn_presets": SN_PRESETS,
            "selected_device": self.selected_device,
            "udp_ports": self.udp_ports,
            "devices": self.device_summaries(),
            "fp_source": self.fingerprints.get("source", "empty"),
            "fp_bearings": len(self.fingerprints.get("bearings", [])),
            "last_analysis": self._last_analysis,
        }


imu_hub = ImuHub()
