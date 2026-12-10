# -*- coding: utf-8 -*-
"""Timestral ONNX 推理引擎 — 官方 core.py 适配: 上游包负责掩码/归一化, ONNX 负责前向"""
import os, sys
BASE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HOME', os.path.join(BASE, 'hf_cache'))
sys.path.insert(0, os.path.join(BASE, 'timestral-main', 'src'))
import numpy as np
import torch
import onnxruntime as ort
from timestral import TimestralForecaster
from timestral.masks import (build_forecast_positions, build_forecast_time_mask,
                             build_two_stream_variate_mask, compute_enc_key_validity,
                             group_first_observed_patch)
from timestral.scaler import clamp_nonfinite, denormalize_quantiles

REVS = {"5m": ("mistralai/Timestral-5M", "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"),
        "28m": ("mistralai/Timestral-28M", "49b26409ac87b5935539a5d8ffe7f397b720db47")}
PS, CTX, NP, H = 32, 512, 16, 1


class TimestralEngine:
    def __init__(self, size):
        repo, rev = REVS[size]
        print(f'loading timestral {size}...', flush=True)
        self.fc = TimestralForecaster.from_pretrained(repo, revision=rev)
        try:
            self.fc.model.to('cpu').float()
        except Exception:
            pass
        self.fc.model.eval()
        self.sess = ort.InferenceSession(
            os.path.join(BASE, 'models', f'Timestral-{size.upper()}-ONNX', 'onnx', 'model.onnx'),
            providers=['CPUExecutionProvider'])
        self.q_levels = self._get_levels()

    def _get_levels(self):
        try:
            cfg = self.fc.config
            for attr in ('quantile_levels', 'output_quantiles', 'quantiles'):
                if hasattr(cfg, attr):
                    v = getattr(cfg, attr)
                    if v is not None:
                        return np.asarray(v, dtype=float)
        except Exception:
            pass
        return np.linspace(0.01, 0.99, 21)

    def _idx(self, target):
        return int(np.abs(self.q_levels - target).argmin())

    def forecast(self, ctx, horizon=32):
        ctx = np.asarray(ctx, dtype=np.float32).reshape(-1)[-CTX:]
        if len(ctx) < CTX:
            ctx = np.concatenate([np.full(CTX - len(ctx), np.nan, dtype=np.float32), ctx])
        x = torch.as_tensor(ctx, dtype=torch.float32)[None, None]
        inputs, mask = self.fc._as_context(x, None)
        rows, obs = [], []
        for sign in (1.0, -1.0):
            r, m, *_ = self.fc._assemble_rows(sign * inputs, mask, 32, None, None)
            rows.append(r.reshape(1, -1))
            obs.append(m.reshape(1, -1))
        rows_t, obs_t = torch.cat(rows), torch.cat(obs)
        scaled, loc, scale = self.fc.model.scale(rows_t, obs_t)
        obs_per_patch = obs_t.unflatten(-1, (NP, PS)).any(dim=-1)
        key_valid = compute_enc_key_validity(obs_per_patch, self.fc.config.attend_missing_patches)
        time_mask = build_forecast_time_mask(NP, H, key_valid, rows_t.device)
        group_ids = torch.arange(2)
        variate_mask = build_two_stream_variate_mask(group_ids, key_valid, H)
        first_obs = group_first_observed_patch(obs_per_patch, group_ids, 2)
        positions = build_forecast_positions(NP, H, first_obs)
        missing = (~obs_t).to(torch.float32)
        feeds = {
            'scaled': scaled.to(torch.float32).numpy(),
            'missing': missing.numpy(),
            'time_mask': time_mask.numpy(),
            'variate_mask': variate_mask.numpy(),
            'positions': positions.to(torch.int64).numpy(),
        }
        preds = self.sess.run(None, feeds)[0]
        preds = torch.as_tensor(preds, dtype=torch.float32)
        raw = denormalize_quantiles(preds, loc[:, -1:].unsqueeze(-1), scale[:, -1:].unsqueeze(-1), self.fc.config.use_asinh)
        raw = self.fc._cap_quantiles(raw[:, None], rows_t[:, None], obs_t[:, None])[:, 0]
        q = 0.5 * (raw[0] + (-raw[1]).flip(-1))
        observed = rows_t[0][obs_t[0].bool()]
        if observed.numel() > 0 and bool((observed >= 0).all()):
            q = q.clamp_min(0)
        q = clamp_nonfinite(q).numpy()
        nq = q.shape[1]
        i10, i50, i90 = self._idx(0.1), self._idx(0.5), self._idx(0.9)
        return (q[:, i50].tolist(), q[:, i10].tolist(), q[:, i90].tolist(), self.q_levels.tolist())
