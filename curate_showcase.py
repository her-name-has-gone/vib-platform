# -*- coding: utf-8 -*-
"""为每个数据集挑选"展示用"案例+预测起点: 覆盖率高(>=80%)且 WAPE 低的组合。
用法: python3 curate_showcase.py   (需要平台服务已在本机 8900 端口运行)
输出: showcase.json
"""
import json
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:8900'
HORIZON = 64
CONTEXT = 512
MODEL = 'chronos-bolt-tiny'
MIN_COVERAGE = 0.80
MAX_CASES = 12          # 每个数据集最多试几个案例
ORIGIN_SAMPLES = 5      # 每个案例试几个起点位置(含末尾)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=120) as r:
        return json.loads(r.read().decode('utf-8'))


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode('utf-8'))


def score(y, o, horizon):
    """对起点 o 做回测, 返回 (coverage, wape, held_n)。"""
    ctx = y[:o + 1]
    if len(ctx) < 16 or len(y) - (o + 1) < 8:
        return None
    d = post('/api/forecast_json', dict(series=ctx, horizon=horizon,
                                        context=min(CONTEXT, len(ctx)), model=MODEL))
    if 'median' not in d:
        return None
    med, q10, q90 = d['median'], d['q10'], d['q90']
    held = y[o + 1: o + 1 + min(horizon, len(d['median']))]
    held = held[:len(med)]
    if len(held) < 8:
        return None
    sa = sum(abs(a) for a in held)
    se = sum(abs(a - p) for a, p in zip(held, med))
    inb = sum(1 for i, a in enumerate(held) if q10[i] <= a <= q90[i])
    return dict(cov=inb / len(held), wape=(se / sa * 100) if sa else 999.0, held=len(held))


def pick_origins(n):
    """候选起点: 均匀撒点 + 末尾默认(重合模式)。"""
    cand = set()
    for k in range(ORIGIN_SAMPLES - 1):
        cand.add(int(n * (k + 1) / ORIGIN_SAMPLES))
    cand.add(max(0, n - 1 - HORIZON))          # 末尾: 预测压在已有数据上
    cand = sorted(x for x in cand if 0 <= x <= n - 1 - 8)
    return cand


def curate(key):
    try:
        cs = get('/api/dataset/%s/cases' % key)['cases']
    except Exception as e:
        return dict(key=key, error='cases: %s' % e)
    best = None
    tried = 0
    for c in cs[:MAX_CASES]:
        try:
            d = get('/api/case/%s/%s' % (key, c['id']))
        except Exception:
            continue
        y = d.get('y') or []
        n = len(y)
        if n < 64:
            continue
        for o in pick_origins(n):
            tried += 1
            s = score(y, o, HORIZON)
            if not s:
                continue
            if best is None or (s['cov'], -s['wape']) > (best['cov'], -best['wape']):
                best = dict(case=c['id'], label=c.get('label'), origin=o, cov=s['cov'], wape=s['wape'],
                            held=s['held'], n=n)
        if best and best['cov'] >= 0.95:
            break
        time.sleep(0.2)
    if best is None:
        return dict(key=key, error='无可用预测')
    best['cov'] = round(best['cov'] * 100, 1)
    best['wape'] = round(best['wape'], 1)
    best['tried'] = tried
    return dict(key=key, **best)


def main():
    datasets = get('/api/datasets')
    keys = [x['key'] for x in datasets]
    out = {}
    print('数据集 | 案例 | 起点 | 覆盖 | WAPE | 隐藏点数 | 尝试次数')
    for k in keys:
        t0 = time.time()
        r = curate(k)
        if 'error' in r:
            print('%s | 失败: %s' % (k, r['error']))
        else:
            print('%(key)s | %(case)s %(label)s | %(origin)s | %(cov)s%% | %(wape)s%% | %(held)s | %(tried)s | %.0fs' % (dict(r, key=r['key']), time.time() - t0) if False else
                  ('%s | %s %s | %s | %s%% | %s%% | %s | %s | %.0fs' % (k, r['case'], r['label'], r['origin'], r['cov'], r['wape'], r['held'], r['tried'], time.time() - t0)))
        if 'error' not in r:
            out[k] = dict(case=r['case'], origin=r['origin'], cov=r['cov'], wape=r['wape'],
                          model=MODEL, horizon=HORIZON)
    with open('showcase.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('已写入 showcase.json, 成功 %d/%d' % (len(out), len(keys)))


if __name__ == '__main__':
    main()
