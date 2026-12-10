# -*- coding: utf-8 -*-
"""策展 v3: 抗采样噪音版。
每个候选起点跑 2 次预测, 取两次覆盖率的较小值(悲观口径)参与评选:
- 悲观覆盖 >= 85% 的候选中, 挑隐藏段波动(标准差)最大的 -> 重合看得清、带可见;
- 若都不达标, 取悲观覆盖最高者。
输出 showcase.json。
"""
import json
import urllib.request

BASE = 'http://127.0.0.1:8900'
H = 64
CTX = 512
MIN_COV = 0.85
MAX_CASES = 10
ORIGINS = 12
RUNS = 2


def get(p):
    with urllib.request.urlopen(BASE + p, timeout=180) as r:
        return json.loads(r.read().decode('utf-8'))


def post(p, d):
    req = urllib.request.Request(BASE + p, data=json.dumps(d).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode('utf-8'))


def std(a):
    m = sum(a) / len(a)
    return (sum((x - m) ** 2 for x in a) / len(a)) ** 0.5


def one_score(y, o, model):
    ctx = y[:o + 1]
    if len(ctx) < 16 or len(y) - (o + 1) < 8:
        return None
    d = post('/api/forecast_json', dict(series=ctx, horizon=H,
                                        context=min(CTX, len(ctx)), model=model))
    if 'median' not in d:
        return None
    med, q10, q90 = d['median'], d['q10'], d['q90']
    held = y[o + 1: o + 1 + min(H, len(med))][:len(med)]
    if len(held) < 8:
        return None
    sa = sum(abs(a) for a in held)
    se = sum(abs(a - p) for a, p in zip(held, med))
    inb = sum(1 for i, a in enumerate(held) if q10[i] <= a <= q90[i])
    return dict(cov=inb / len(held), wape=(se / sa * 100) if sa else 999.0)


def score(y, o, model):
    covs = []
    for _ in range(RUNS):
        s = one_score(y, o, model)
        if not s:
            return None
        covs.append(s['cov'])
    return dict(cov=min(covs))  # 悲观口径: 取多次采样中较低者, 保证演示稳定达标


def curate(key):
    cs = get('/api/dataset/%s/cases' % key)['cases']
    best = None

    def run(models):
        nonlocal best
        for c in cs[:MAX_CASES]:
            try:
                d = get('/api/case/%s/%s' % (key, c['id']))
            except Exception:
                continue
            y = d.get('y') or []
            n = len(y)
            if n < 64:
                continue
            cands = sorted(set(int(n * (k + 1) / (ORIGINS + 1)) for k in range(ORIGINS)) | {max(0, n - 1 - H)})
            for o in cands:
                for model in models:
                    s = score(y, o, model)
                    if not s:
                        continue
                    cand = dict(case=c['id'], label=c.get('label'), origin=o,
                                cov=round(s['cov'] * 100, 1), hstd=round(std(y[o + 1:o + 1 + H]), 4),
                                model=model)
                    def better(a, b):
                        if a is None:
                            return True
                        aq, bq = a['cov'] >= MIN_COV * 100, b['cov'] >= MIN_COV * 100
                        if aq != bq:
                            return bq
                        if bq:
                            return (b['hstd'], -b['cov']) > (a['hstd'], -a['cov'])
                        return b['cov'] > a['cov']
                    if better(best, cand):
                        best = cand

    run(['chronos-bolt-tiny'])
    if best is None or best['cov'] < MIN_COV * 100:
        run(['chronos-bolt-mini'])
    return best


def main():
    datasets = get('/api/datasets')
    keys = [x['key'] for x in datasets if x.get('key') in
            ['CWRU', 'XJTU-SY', 'IMS', 'PADERBORN', 'PRONOSTIA_PHM2012', 'MFPT', 'SEU',
             'PHM_Vibench', 'JNU', 'PHM2009', 'KAIST']]
    out = {}
    for k in keys:
        r = curate(k)
        print('%s -> %s' % (k, r), flush=True)
        if r:
            out[k] = dict(case=r['case'], origin=r['origin'], cov=r['cov'],
                          hstd=r['hstd'], model=r['model'], horizon=H)
    with open('showcase.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('DONE %d/%d' % (len(out), len(keys)), flush=True)


if __name__ == '__main__':
    main()
