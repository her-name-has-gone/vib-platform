#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""振动时序预测 Playground 后端 — 还原 tsfm.ai/playground 的预测+回测功能

- 模型: Chronos-Bolt Tiny (CPU 推理), 权重从 hf-mirror 下载
- 模型加载失败时回退到朴素基线(末值重复+历史差分量级的区间), 平台仍可演示
- 数据: CSV 上传(时间列+数值列) 或 JSON 数组; 单次最多取最近 3000 点
"""
import os, re, io, time, json, zipfile, subprocess, glob
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HOME', os.path.join(BASE, 'hf_cache'))
MAX_POINTS = 3000
MAX_CONTEXT = 512
MAX_HORIZON = 64
DATASETS_DIR = os.path.join(BASE, 'datasets')

app = FastAPI(title='Vib Playground')
app.mount('/static', StaticFiles(directory=os.path.join(BASE, 'static')), name='static')

MODELS = {
    'chronos-bolt-tiny': dict(id='amazon/chronos-bolt-tiny', name='Chronos-Bolt Tiny',
                              params='9M', size='33 MB', max_horizon=64, context=512, company='Amazon',
                              desc='基于 T5 编码器-解码器的时间序列基础模型，输出 5 档分位数预测，速度最快，适合快速演示与短序列预测。',
                              license='Apache 2.0（Amazon）'),
    'chronos-bolt-mini': dict(id='amazon/chronos-bolt-mini', name='Chronos-Bolt Mini',
                              params='21M', size='85 MB', max_horizon=64, context=512, company='Amazon',
                              desc='Chronos-Bolt 系列的更大版本，同 64 步预测能力，精度更高、推理稍慢，适合质量优先的场景。',
                              license='Apache 2.0（Amazon）'),
    'timestral-5m': dict(id='mistralai/Timestral-5M', name='Timestral 5M',
                         params='5M', size='21 MB', max_horizon=32, context=512, company='Mistral AI',
                         desc='Mistral 的轻量时序模型，一次输出 32 步、21 档分位数（P1~P99），小体积高性能。',
                         license='Modified MIT（Mistral AI，含营收门槛条款）'),
    'timestral-28m': dict(id='mistralai/Timestral-28M', name='Timestral 28M',
                          params='28M', size='115 MB', max_horizon=32, context=512, company='Mistral AI',
                          desc='Timestral 系列的大版本，同为 32 步 21 档分位数，容量更大、预测更稳健。',
                          license='Modified MIT（Mistral AI，含营收门槛条款）'),
}

_state = {'pipes': {}, 'errs': {}, 'loading': set(), 'ts': {}, 'ts_loading': set()}


def get_model(mkey='chronos-bolt-tiny'):
    if mkey in _state['pipes']:
        return _state['pipes'][mkey]
    if mkey in _state['loading']:
        raise RuntimeError('模型加载中，请稍后重试')
    if mkey in _state['errs']:
        raise RuntimeError(_state['errs'][mkey])
    _state['loading'].add(mkey)
    try:
        from chronos import ChronosBoltPipeline
        pipe = ChronosBoltPipeline.from_pretrained(MODELS[mkey]['id'], device_map='cpu', torch_dtype='float32')
        _state['pipes'][mkey] = pipe
        _state['loading'].discard(mkey)
        return pipe
    except Exception as e:
        _state['loading'].discard(mkey)
        _state['errs'][mkey] = f'{type(e).__name__}: {e}'
        raise


def get_ts(mkey):
    if mkey in _state['ts']:
        return _state['ts'][mkey]
    if mkey in _state['ts_loading']:
        raise RuntimeError('模型加载中，请稍后重试')
    _state['ts_loading'].add(mkey)
    try:
        import sys as _s
        _s.path.insert(0, BASE)
        from timestral_engine import TimestralEngine
        eng = TimestralEngine('5m' if mkey == 'timestral-5m' else '28m')
        _state['ts'][mkey] = eng
        _state['ts_loading'].discard(mkey)
        return eng
    except Exception as e:
        _state['ts_loading'].discard(mkey)
        _state['errs'][mkey] = f'{type(e).__name__}: {e}'
        raise


def preload_models():
    import threading
    def _warm():
        for k in MODELS:
            try:
                if k.startswith('timestral'):
                    get_ts(k)
                else:
                    get_model(k)
                print(f'preload {k} OK', flush=True)
            except Exception as e:
                print(f'preload {k} FAIL {e}', flush=True)
    threading.Thread(target=_warm, daemon=True).start()


def forecast(values, horizon, mkey='chronos-bolt-tiny'):
    """返回 (median, q10, q90, warn, model_name)"""
    values = np.asarray(values, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        if mkey.startswith('timestral'):
            hz = min(horizon, 32)
            med, q10, q90, _lv = get_ts(mkey).forecast(values, hz)
            return (med[:hz], q10[:hz], q90[:hz], None, MODELS[mkey]['name'])
        pipe = get_model(mkey)
        import torch
        ctx = torch.tensor(values, dtype=torch.float32)
        with torch.no_grad():
            q = pipe.predict(inputs=ctx, prediction_length=horizon)
        q = np.asarray(q)
        if q.ndim == 3:
            q = q[0]
        # 布局: (分位数, 步长) 或 (步长, 分位数) — 自适应转为 (步长, 分位数)
        if q.shape[1] == horizon and q.shape[0] != horizon:
            q = q.T
        nq = q.shape[1]
        return (q[:, nq // 2].tolist(), q[:, 0].tolist(), q[:, -1].tolist(),
                None, MODELS[mkey]['name'])
    except Exception as e:
        d = np.abs(np.diff(values))
        sigma = float(np.median(d)) if len(d) > 1 else 1e-6
        med = np.full(horizon, float(values[-1]))
        return (med.tolist(),
                (med - 1.28 * sigma).tolist(),
                (med + 1.28 * sigma).tolist(),
                f'模型不可用, 已回退到朴素基线 ({type(e).__name__})', 'naive-baseline')


def parse_csv(content: bytes):
    df = pd.read_csv(io.BytesIO(content))
    if len(df.columns) == 0:
        raise ValueError('空 CSV')
    TIME_PAT = re.compile(r'^(t|time|timestamp|datetime|date|ds|ts|index|hour|day|period)$', re.I)
    tcol = next((c for c in df.columns if TIME_PAT.match(str(c).strip())), None)
    if tcol is None:
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                try:
                    pd.to_datetime(df[c])
                    tcol = c
                    break
                except Exception:
                    continue
    num_cols = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        raise ValueError('CSV 至少要有一个数值列')
    vcol = next((c for c in num_cols if any(k in c.lower() for k in ('value', 'val', 'target', 'y'))), num_cols[0])
    y = df[vcol].dropna().astype(float).values[-MAX_POINTS:]
    if tcol:
        t = pd.to_datetime(df[tcol][df[vcol].notna()]).values[-MAX_POINTS:]
        dt = float((np.datetime64(t[-1], 's') - np.datetime64(t[0], 's')).astype(np.int64)) / max(len(t) - 1, 1) if len(t) > 1 else 0.0
    else:
        t = None
        dt = 1.0
    return y, t, vcol, dt, num_cols


class ForecastReq(BaseModel):
    series: list[float]
    horizon: int = 24
    context: int = 256
    model: str = 'chronos-bolt-tiny'


def _do_forecast(y, horizon, context, t, dt, mkey='chronos-bolt-tiny'):
    horizon = max(1, min(int(horizon), MAX_HORIZON))
    context = max(16, min(int(context), MAX_CONTEXT))
    t0 = time.time()
    ctx = y[-context:]
    med, q10, q90, warn, mname = forecast(ctx, horizon, mkey)
    hist = y.tolist()
    if t is not None:
        import numpy as _np
        t_hist = t[-len(hist):].astype('datetime64[s]').astype('int64').tolist()
        t_fut = [t_hist[-1] + int((i + 1) * dt) for i in range(horizon)]
    else:
        t_hist = list(range(len(hist)))
        t_fut = [len(hist) + i for i in range(horizon)]
    return dict(model=mname, warn=warn,
                history=hist, history_t=t_hist,
                median=med, q10=q10, q90=q90, forecast_t=t_fut,
                elapsed_s=round(time.time() - t0, 2))


@app.post('/api/forecast_json')
def api_forecast_json(req: ForecastReq):
    y = np.asarray(req.series, dtype=float)
    y = y[-MAX_POINTS:]
    mkey = req.model if req.model in MODELS else 'chronos-bolt-tiny'
    return JSONResponse(_do_forecast(y, req.horizon, req.context, None, 1.0, mkey))


class SimilarReq(BaseModel):
    series: list[float]
    topk: int = 8
    exclude_key: str = ''
    exclude_case: str = ''


@app.post('/api/similar')
def api_similar(req: SimilarReq):
    """波形相似检索: z 归一化 + 滑动互相关(模板匹配), 在全部数据集案例中找形状最像的段落。
    首次调用需逐个加载案例建索引, 约半分钟; 之后有缓存。"""
    from scipy.signal import fftconvolve
    q = np.asarray(req.series, dtype=float)[-4000:]
    if len(q) < 16:
        return JSONResponse(dict(error='查询波形太短(至少16点)'))
    m = len(q)
    x = q - q.mean()
    nx = float(np.linalg.norm(x)) or 1.0
    hits = []
    with open(os.path.join(BASE, 'datasets.json'), encoding='utf-8') as f:
        ds_list = json.load(f)
    for ds in ds_list:
        key = ds.get('key', '')
        try:
            d = json.loads(api_dataset_cases(key).body)
            cases = d.get('cases') or []
        except Exception:
            continue
        for c in cases:
            if req.exclude_key and req.exclude_case and key == req.exclude_key and c['id'] == req.exclude_case:
                continue  # 排除查询自身来源的案例
            try:
                d = json.loads(api_case(key, c['id']).body)
                y = d.get('y') or []
            except Exception:
                continue
            y = np.asarray(y, dtype=float)
            if len(y) < m:
                continue
            yc = y - y.mean()
            cc = fftconvolve(yc, x[::-1], mode='valid')
            y2 = yc * yc
            cs = np.concatenate(([0.0], np.cumsum(y2)))
            win = cs[m:] - cs[:-m]
            scores = cc / (nx * np.sqrt(np.maximum(win, 1e-12)))
            k = int(np.argmax(scores))
            best = float(scores[k])
            hits.append(dict(key=key, name=ds.get('name_cn') or key, case=c['id'],
                             label=c.get('label', ''), score=round(best, 4), offset=k,
                             sr=d.get('sr', ''), segment=y[k:k + m].tolist()))
    hits.sort(key=lambda h: -h['score'])
    return JSONResponse(dict(query_n=len(q), topk=req.topk, hits=hits[:req.topk]))


@app.get('/api/models')
def api_models():
    out = []
    for k, m in MODELS.items():
        out.append(dict(key=k, id=m['id'], name=m['name'], company=m['company'], params=m['params'],
                        size=m['size'], max_horizon=m['max_horizon'], context=m.get('context', 512),
                        desc=m.get('desc', ''), license=m.get('license', ''),
                        loaded=(k in _state['pipes']),
                        loading=(k in _state['loading']),
                        error=_state['errs'].get(k)))
    return JSONResponse(out)


@app.post('/api/parse_csv')
async def api_parse_csv(file: UploadFile = File(...)):
    content = await file.read()
    y, t, vcol, dt, num_cols = parse_csv(content)
    df = pd.read_csv(io.BytesIO(content))
    cols = {c: df[c].dropna().astype(float).values[-MAX_POINTS:].tolist() for c in num_cols}
    return JSONResponse(dict(series=y.tolist(), column=vcol, columns=cols, n=int(len(y)), dt=dt))


@app.post('/api/forecast_csv')
async def api_forecast_csv(file: UploadFile = File(...), horizon: int = Form(24), context: int = Form(256)):
    content = await file.read()
    y, t, vcol, dt = parse_csv(content)
    return JSONResponse(_do_forecast(y, horizon, context, t, dt))


class BacktestReq(BaseModel):
    series: list[float]
    horizon: int = 24
    context: int = 256
    windows: int = 4


@app.post('/api/backtest')
def api_backtest(req: BacktestReq):
    y = np.asarray(req.series, dtype=float)[-MAX_POINTS:]
    horizon = max(1, min(int(req.horizon), MAX_HORIZON))
    context = max(16, min(int(req.context), MAX_CONTEXT))
    windows = max(1, min(int(req.windows), 10))
    n = len(y)
    actual, pred = [], []
    for w in range(windows):
        i_end = n - (windows - 1 - w) * horizon
        i0 = i_end - horizon
        if i0 - context < 0:
            continue
        ctx = y[i0 - context:i0]
        med, _, _, _, _ = forecast(ctx, horizon)
        actual.extend(y[i0:i_end].tolist())
        pred.extend(med)
    if not actual:
        return JSONResponse(dict(error='数据太短, 无法回测', actual=[], pred=[], mae=None, mape=None))
    actual_a = np.array(actual)
    pred_a = np.array(pred)
    mae = float(np.mean(np.abs(actual_a - pred_a)))
    with np.errstate(divide='ignore', invalid='ignore'):
        ape = np.abs(actual_a - pred_a) / np.abs(actual_a)
        mape = float(np.nanmean(ape) * 100)
    return JSONResponse(dict(actual=actual, pred=pred, mae=round(mae, 4), mape=round(mape, 2), windows=windows))


def _dual_csvs(key, zip_name):
    d = os.path.join(DATASETS_DIR, key)
    ext = os.path.join(d, zip_name.replace('.zip', ''))
    if os.path.isdir(ext):
        files = sorted(glob.glob(os.path.join(ext, '**', '*.csv'), recursive=True))
        return 'dir', [os.path.relpath(f, ext) for f in files], ext
    z = os.path.join(d, zip_name)
    if os.path.exists(z):
        zf = zipfile.ZipFile(z)
        return 'zip', [n for n in zf.namelist() if n.endswith('.csv')], z
    return 'none', [], None


def _dual_read(zip_name, name, mode, container):
    if mode == 'dir':
        with open(os.path.join(container, name), 'rb') as f:
            return f.read()
    if mode == 'zip':
        zf = zipfile.ZipFile(container)
        return zf.read(name)
    raise FileNotFoundError(name)


CWRU_LABELS = ['正常', '内圈 0.007', '滚动体 0.007', '外圈 0.007', '内圈 0.014',
               '滚动体 0.014', '外圈 0.014', '内圈 0.021', '滚动体 0.021', '外圈 0.021']


def _segment_stats(y):
    y = np.asarray(y, float)
    return dict(rms=round(float(np.sqrt((y ** 2).mean())), 4),
                peak=round(float(np.abs(y).max()), 4),
                n=int(len(y)))


def _case_response(key, case_id, label, y, sr):
    y = np.asarray(y, float).reshape(-1)
    y = y[:4000]
    t = np.round(np.arange(len(y)) / sr * 1000, 3)
    return dict(key=key, case_id=case_id, label=label, sr=f'{sr/1000:.1f}kHz',
                t=t.tolist(), y=y.tolist(), stats=_segment_stats(y))


def parse_tim(path):
    """MTS RPC III .tim: 7680B 头(32B 单元键值对) + float32 [帧][点][通道]"""
    data = open(path, 'rb').read()
    hdr = data[:7680]
    cells = [hdr[i:i+32].split(b'\x00')[0].decode('latin1') for i in range(0, 7680, 32)]
    d = {}
    for k, v in zip(cells[0::2], cells[1::2]):
        if k:
            d[k] = v
    dt = float(d['DELTA_T'])
    frames = int(d['FRAMES'])
    pts = int(d['PTS_PER_FRAME'])
    chans, i = [], 1
    while True:
        m = d.get(f'MAP.CHAN_{i}')
        if not m:
            break
        chans.append(m)
        i += 1
    fl = np.frombuffer(data, dtype='<f4', offset=7680)
    return dt, frames, pts, chans, fl


@app.get('/api/dataset/{key}/cases')
def api_dataset_cases(key: str):
    p = os.path.join(DATASETS_DIR, key)
    if not os.path.isdir(p):
        return JSONResponse(dict(error='数据集未下载'))
    try:
        if key == 'XJTU-SY':
            _mode, _names, _c = _dual_csvs(key, 'XJTU-SY_Bearing_Datasets.zip')
            groups = {}
            for n in _names:
                parts = n.split('/')
                cond, bear = parts[-3], parts[-2]
                groups.setdefault(cond, {}).setdefault(bear, 0)
                groups[cond][bear] += 1
            cases = []
            for cond in sorted(groups):
                for bear in sorted(groups[cond]):
                    cases.append(dict(id=f'{cond}__{bear}', label=f'{cond} · {bear}',
                                      group=cond, n=groups[cond][bear]))
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'PRONOSTIA_PHM2012':
            _mode, _names, _c = _dual_csvs(key, 'ieee-phm-2012-data-challenge-dataset.zip')
            names = [n for n in _names if 'Full_Test_Set/' in n]
            groups = {}
            for n in names:
                bear = n.split('/')[-2]
                groups.setdefault(bear, 0)
                groups[bear] += 1
            cases = [dict(id=b, label=b, group='Full Test Set', n=groups[b]) for b in sorted(groups)]
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'PHM_Vibench':
            files = sorted(glob.glob(os.path.join(p, '*.h5')))
            cases = [dict(id=os.path.basename(f), label=os.path.basename(f).replace('.h5', '').replace('RM_', ''),
                          group='来源', n=1) for f in files]
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'CWRU':
            df = pd.read_csv(os.path.join(p, 'CWRU.csv'))
            cases = []
            for fs in sorted(df['fault_size'].unique()):
                sub = df[df['fault_size'] == fs]
                for lab in sorted(sub['label'].unique()):
                    n = int((sub['label'] == lab).sum())
                    cases.append(dict(id=f'{str(fs)}_{int(lab)}', label=CWRU_LABELS[int(lab)] if int(lab) < len(CWRU_LABELS) else f'标签{int(lab)}',
                                      group=f'故障尺寸 {fs}', n=n))
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'MFPT':
            df = pd.read_csv(os.path.join(p, 'MFPT.csv'))
            lab_col = 'label' if 'label' in df.columns else df.columns[-1]
            cond_col = 'condition' if 'condition' in df.columns else None
            bt_col = 'bearing_type' if 'bearing_type' in df.columns else None
            cases = []
            for lab in sorted(df[lab_col].unique()):
                sub = df[df[lab_col] == lab]
                cond = str(sub[cond_col].iloc[0]) if cond_col else ''
                bt = str(sub[bt_col].iloc[0]) if bt_col else ''
                cases.append(dict(id=str(int(lab)), label=(bt if bt else f'类型 {int(lab)}'),
                                  group=(cond if cond else '工况分组'), n=int(len(sub))))
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'PADERBORN':
            dirs = sorted(d for d in os.listdir(os.path.join(p, 'data')) if os.path.isdir(os.path.join(p, 'data', d)))
            cases = []
            for d in dirs:
                n = 1
                if os.path.exists(os.path.join(p, 'data', d, 'vibration.npy')):
                    a = np.load(os.path.join(p, 'data', d, 'vibration.npy'))
                    n = int(a.shape[0])
                cases.append(dict(id=d, label=d, group='轴承', n=n))
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'JNU':
            import re as _re
            files = sorted(f for f in glob.glob(os.path.join(p, '**', '*.csv'), recursive=True) if '.cache' not in f)
            gmap = {'n': '正常', 'ib': '内圈故障', 'ob': '外圈故障'}
            cases = []
            for f in files:
                base = os.path.basename(f)
                m = _re.match(r'[a-z]+', base)
                cases.append(dict(id=base, label=base.replace('.csv', ''), group=gmap.get(m.group(0) if m else '', '其他'), n=1))
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'SEU':
            files = sorted(f for f in glob.glob(os.path.join(p, '**', '*.mat'), recursive=True) if '.cache' not in f)
            cases = []
            for f in files:
                base = os.path.basename(f)
                cases.append(dict(id=base, label=base.replace('.mat', ''),
                                  group=('正常' if base.startswith('normal') else '轴承故障'), n=1))
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'IMS':
            files = sorted(glob.glob(os.path.join(p, '*.h5')))
            if files:
                cases = [dict(id=os.path.basename(f), label=os.path.basename(f).replace('.h5', ''), group='试验数据', n=1) for f in files]
                return JSONResponse(dict(key=key, cases=cases))
        if key == 'KAIST':
            files = sorted(glob.glob(os.path.join(p, '*.mat')))
            cases = []
            for f in files:
                base = os.path.basename(f)[:-4]
                parts = base.split('_', 1)
                cases.append(dict(id=os.path.basename(f), label=parts[1], group=f'负载 {parts[0]}', n=1))
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'PHM2009':
            import re as _re
            files = [x for x in glob.glob(os.path.join(p, '*.csv')) if '.cache' not in x]
            files.sort(key=lambda x: int(_re.search(r'Run_(\d+)', x).group(1)))
            cases = [dict(id=os.path.basename(f)[:-4], label=os.path.basename(f)[:-4], group='竞赛文件', n=1) for f in files]
            return JSONResponse(dict(key=key, cases=cases))
        if key == 'PANBO':
            cases = []
            for f in sorted(glob.glob(os.path.join(p, '*.tim'))):
                base = os.path.basename(f)[:-4].replace('_DRV_FIN_RSP_REF_ext', '')
                cases.append(dict(id=os.path.basename(f), label=base, group='发生传感器(512Hz)', n=1))
            for f in sorted(glob.glob(os.path.join(p, 'imu_*.csv'))):
                cases.append(dict(id=os.path.basename(f), label=os.path.basename(f)[:-4], group='前轮IMU(1kHz)', n=1))
            return JSONResponse(dict(key=key, cases=cases))
        return JSONResponse(dict(error=f'未知数据集 {key}'))
    except Exception as e:
        return JSONResponse(dict(error=f'{type(e).__name__}: {e}'))


_case_cache = {}


@app.get('/api/case/{key}/{case_id}')
def api_case(key: str, case_id: str):
    ck = (key, case_id)
    if ck not in _case_cache:
        resp = _api_case_impl(key, case_id)
        _case_cache[ck] = json.loads(resp.body)
    return JSONResponse(_case_cache[ck])


def _api_case_impl(key: str, case_id: str):
    p = os.path.join(DATASETS_DIR, key)
    try:
        if key == 'XJTU-SY':
            cid = case_id.replace('__', '/')
            _mode, _names, _c = _dual_csvs(key, 'XJTU-SY_Bearing_Datasets.zip')
            fs = sorted(n for n in _names if n.startswith(cid + '/'))
            mid = fs[len(fs) // 2]
            df = pd.read_csv(io.BytesIO(_dual_read('XJTU-SY_Bearing_Datasets.zip', mid, _mode, _c)))
            return JSONResponse(_case_response(key, case_id, f'{cid} · {mid.split("/")[-1]}',
                                               df['Horizontal_vibration_signals'].values, 25600))
        if key == 'PRONOSTIA_PHM2012':
            _mode, _names, _c = _dual_csvs(key, 'ieee-phm-2012-data-challenge-dataset.zip')
            fs = sorted(n for n in _names if n.startswith('Full_Test_Set/' + case_id + '/'))
            mid = fs[len(fs) // 2]
            df = pd.read_csv(io.BytesIO(_dual_read('ieee-phm-2012-data-challenge-dataset.zip', mid, _mode, _c)), header=None, skiprows=1)
            col = df.shape[1] - 2 if df.shape[1] >= 5 else df.shape[1] - 1
            return JSONResponse(_case_response(key, case_id, f'{case_id} · {mid.split("/")[-1]}',
                                               df.iloc[:, max(col, 0)].values, 25600))
        if key == 'PHM_Vibench':
            import h5py
            with h5py.File(os.path.join(p, case_id), 'r') as hf:
                ks = sorted(hf.keys(), key=lambda k: int(k))
                mid = ks[len(ks) // 2]
                y = np.asarray(hf[mid]).reshape(-1)
            return JSONResponse(_case_response(key, case_id, f'{case_id} · 记录 {mid}', y, 25600))
        if key == 'CWRU':
            import ast as _ast
            df = pd.read_csv(os.path.join(p, 'CWRU.csv'))
            fs, lab = case_id.split('_')
            sub = df[(df['fault_size'] == float(fs)) & (df['label'] == float(lab))]
            fcol = next((c for c in ['vibration_raw', 'all_features', 'features'] if c in sub.columns), 'all_features')
            segs = sub[fcol].apply(lambda s: np.array(_ast.literal_eval(s) if isinstance(s, str) else s)[0]).values
            if len(segs) == 0:
                return JSONResponse(dict(error='该工况下没有数据'))
            label = CWRU_LABELS[int(lab)] if int(lab) < len(CWRU_LABELS) else f'标签{lab}'
            return JSONResponse(dict(key=key, case_id=case_id, label=f'{label} · 特征1 序列 ({len(segs)} 段)',
                                     sr='分段序号', t=np.arange(len(segs)).tolist(), y=segs.tolist(),
                                     stats=_segment_stats(segs)))
        if key == 'MFPT':
            import ast as _ast
            df = pd.read_csv(os.path.join(p, 'MFPT.csv'))
            sub = df[df['label'] == float(case_id)]
            fcol = next((c for c in ['vibration_raw', 'all_features', 'features'] if c in sub.columns), None)
            if fcol is None:
                return JSONResponse(dict(error='未找到信号列'))
            segs = sub[fcol].apply(lambda s: np.array(_ast.literal_eval(s) if isinstance(s, str) else s)[0]).values
            return JSONResponse(dict(key=key, case_id=case_id, label=f'类型 {case_id} · 原始振动 ({len(segs)} 段)',
                                     sr='分段序号', t=np.arange(len(segs)).tolist(), y=segs.tolist(),
                                     stats=_segment_stats(segs)))
        if key == 'PADERBORN':
            a = np.load(os.path.join(p, 'data', case_id, 'vibration.npy'))
            ch = a[:, 0] if a.ndim > 1 else a
            y = ch[len(ch) // 2: len(ch) // 2 + 4000]
            return JSONResponse(_case_response(key, case_id, f'{case_id} · 通道0', y, 64000))
        if key == 'JNU':
            fpath = next((x for x in glob.glob(os.path.join(p, '**', case_id), recursive=True) if '.cache' not in x), None)
            if fpath is None:
                return JSONResponse(dict(error=f'文件不存在 {case_id}'))
            df = pd.read_csv(fpath)
            cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            y = df[cols[0]].dropna().values[:4000]
            return JSONResponse(_case_response(key, case_id, case_id, y, 25600))
        if key == 'SEU':
            import scipy.io as _sio
            m = _sio.loadmat(os.path.join(p, case_id))
            arr = next((m[k] for k in m if isinstance(m[k], np.ndarray) and m[k].size > 1000), None)
            if arr is None:
                return JSONResponse(dict(error='mat 内未找到信号'))
            y = np.asarray(arr).reshape(-1)[:4000]
            return JSONResponse(_case_response(key, case_id, case_id, y, 25600))
        if key == 'IMS':
            import h5py as _h5
            with _h5.File(os.path.join(p, case_id), 'r') as hf:
                ks = sorted(hf.keys(), key=lambda k: int(k))
                y = np.asarray(hf[ks[len(ks) // 2]]).reshape(-1)[:4000]
            return JSONResponse(_case_response(key, case_id, case_id, y, 25600))
        if key == 'KAIST':
            import scipy.io as _sio
            m = _sio.loadmat(os.path.join(p, case_id))
            sig = m['Signal'][0, 0]['y_values'][0, 0]['values']
            y = np.asarray(sig, dtype=float)[:4000, 0]
            return JSONResponse(_case_response(key, case_id, case_id + ' · 壳体A-x向振动', y, 25600))
        if key == 'PHM2009':
            df = pd.read_csv(os.path.join(p, case_id + '.csv'), nrows=4000)
            col = df.columns[0]
            y = df[col].dropna().values
            return JSONResponse(_case_response(key, case_id, case_id + ' · 输入轴加速度', y, 66670))
        if key == 'PANBO':
            if case_id.endswith('.tim'):
                dt, frames, pts, chans, fl = parse_tim(os.path.join(p, case_id))
                y = np.asarray(fl, dtype=np.float64).reshape(frames, pts, len(chans))[:, :, 0].ravel()
                return JSONResponse(_case_response(key, case_id, case_id[:-4] + ' · ' + chans[0], y, int(round(1.0 / dt))))
            df = pd.read_csv(os.path.join(p, case_id), nrows=4000)
            col = next((c for c in ['raw_ax', 'raw_ay', 'raw_az', 'raw_gx', 'raw_gy', 'raw_gz'] if c in df.columns), df.columns[0])
            y = df[col].dropna().values
            return JSONResponse(_case_response(key, case_id, case_id[:-4] + ' · ' + col, y, 1000))
        return JSONResponse(dict(error=f'未知数据集 {key}'))
    except Exception as e:
        return JSONResponse(dict(error=f'{type(e).__name__}: {e}'))


@app.get('/api/datasets')
def api_datasets():
    with open(os.path.join(BASE, 'datasets.json'), encoding='utf-8') as f:
        data = json.load(f)
    for d in data:
        key = d.get('key', '')
        p = os.path.join(DATASETS_DIR, key) if key else ''
        if key and os.path.isdir(p):
            try:
                out = subprocess.run(['du', '-sb', p], capture_output=True, text=True, timeout=60)
                gb = round(int(out.stdout.split()[0]) / 1e9, 1)
            except Exception:
                gb = 0.0
            d['local'] = {'downloaded': True, 'size_gb': gb}
        else:
            d['local'] = {'downloaded': False, 'size_gb': 0}
    return JSONResponse(data)


@app.get('/api/showcase')
def api_showcase():
    p = os.path.join(BASE, 'showcase.json')
    if os.path.isfile(p):
        with open(p, encoding='utf-8') as f:
            return JSONResponse(json.load(f))
    return JSONResponse(dict())


def _sample_response(key, file_label, y, sr_hz):
    y = np.asarray(y, dtype=float)
    y = y[:4000]
    t = np.round(np.arange(len(y)) / sr_hz * 1000, 3)
    return dict(key=key, file=file_label, n=len(y), sr=f'{sr_hz/1000:.1f}kHz',
                t=t.tolist(), y=y.tolist(),
                stats=dict(rms=round(float(np.sqrt((y ** 2).mean())), 3),
                           peak=round(float(np.abs(y).max()), 3),
                           mean=round(float(y.mean()), 3)))


@app.get('/api/preview/{key}')
def api_preview(key: str):
    p = os.path.join(DATASETS_DIR, key)
    if not os.path.isdir(p):
        return JSONResponse(dict(error='该数据集尚未下载到本机'))
    try:
        if key == 'XJTU-SY':
            z = zipfile.ZipFile(os.path.join(p, 'XJTU-SY_Bearing_Datasets.zip'))
            csvs = [n for n in z.namelist() if n.endswith('.csv')]
            df = pd.read_csv(io.BytesIO(z.read(csvs[0])))
            return JSONResponse(_sample_response(key, csvs[0], df['Horizontal_vibration_signals'].values, 25600))
        if key == 'PRONOSTIA_PHM2012':
            z = zipfile.ZipFile(os.path.join(p, 'ieee-phm-2012-data-challenge-dataset.zip'))
            csvs = [n for n in z.namelist() if n.endswith('.csv')]
            df = pd.read_csv(io.BytesIO(z.read(csvs[0])), header=None, skiprows=1)
            return JSONResponse(_sample_response(key, csvs[0], df.iloc[:, 4].values, 25600))
        if key == 'PHM_Vibench':
            import glob as _g
            files = sorted(_g.glob(os.path.join(p, '*.h5')))
            if not files:
                return JSONResponse(dict(error='未找到 .h5 文件'))
            import h5py
            with h5py.File(files[0], 'r') as hf:
                found = None
                def find1d(obj):
                    nonlocal found
                    if found is not None:
                        return
                    if isinstance(obj, h5py.Dataset) and obj.ndim >= 1 and obj.shape[0] > 1000:
                        found = obj
                        return
                    if isinstance(obj, h5py.Group):
                        for k in obj.keys():
                            find1d(obj[k])
                find1d(hf)
                if found is None:
                    return JSONResponse(dict(error='h5 内未找到一维信号'))
                y = np.asarray(found[:4000]).reshape(-1)[:4000]
                return JSONResponse(_sample_response(key, os.path.basename(files[0]), y, 25600))
        return JSONResponse(dict(error=f'未知数据集 {key}'))
    except Exception as e:
        return JSONResponse(dict(error=f'{type(e).__name__}: {e}'))


@app.get('/', response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, 'static', 'index.html'), encoding='utf-8') as f:
        return HTMLResponse(f.read())


@app.get('/models', response_class=HTMLResponse)
def models_page():
    with open(os.path.join(BASE, 'static', 'models.html'), encoding='utf-8') as f:
        return HTMLResponse(f.read())


@app.get('/datasets', response_class=HTMLResponse)
def datasets_page():
    with open(os.path.join(BASE, 'static', 'datasets.html'), encoding='utf-8') as f:
        return HTMLResponse(f.read())


preload_models()


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8900)
