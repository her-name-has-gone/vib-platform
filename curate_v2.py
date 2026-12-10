# -*- coding: utf-8 -*-
"""策展 v2: 展示目标是"看得见重合、带可见、覆盖率高"。
挑选规则: 覆盖率 >= 88% 的候选中, 取隐藏段波动(标准差)最大的;
若都不达标, 退而取覆盖率最高的。
输出 showcase.json (v2 结构: case/origin/cov/wape/model/horizon/held_std)
"""
import json
import urllib.request

BASE = 'http://127.0.0.1:8900'
H = 64
CTX = 512
MIN_COV = 0.88
MAX_CASES = 8
ORIGINS = 10
MODELS = ['chronos-bolt-tiny', 'chronos-bolt-mini']


def get(p):
    with urllib.request.urlopen(BASE + p, timeout=180) as r:
        return json.loads(r.read().decode('utf-8'))


def post(p, d):
    req = urllib.request.Request(BASE + p, data=json.dumps(d).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode('utf-8'))


def mean(a):
    return sum(a) / len(a)


def std(a):
    m = mean(a)
    return (sum((x - m) ** 2 for x in a) / len(a)) ** 0.5


def score(y, o, model):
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
    return dict(cov=inb / len(held), wape=(se / sa * 100) if sa else 999.0, hstd=std(held))


def curate(key):
    cs = get('/api/dataset/%s/cases' % key)['cases']
    best = None

    def run(use_mini):
        nonlocal best
        models = ['chronos-bolt-mini'] if use_mini else ['chronos-bolt-tiny']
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
                    def better(a, b):
                        if a is None:
                            return True
                        aq, bq = a['cov'] >= MIN_COV, b['cov'] >= MIN_COV
                        if aq != bq:
                            return bq
                        if bq:
                            return (b['hstd'], -b['wape']) > (a['hstd'], -a['wape'])
                        return (b['cov'], -b['wape']) > (a['cov'], -a['wape'])
                    cand = dict(case=c['id'], label=c.get('label'), origin=o, cov=round(s['cov'] * 100, 1),
                                wape=round(s['wape'], 1), hstd=round(s['hstd'], 4), model=model)
                    if better(best, cand):
                        best = cand

    run(False)
    if best is None or best['cov'] < MIN_COV:
        run(True)  # tiny 不达标的数据集再试 mini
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
            out[k] = dict(case=r['case'], origin=r['origin'], cov=r['cov'], wape=r['wape'],
                          hstd=r['hstd'], model=r['model'], horizon=H)
    with open('showcase.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('DONE %d/%d' % (len(out), len(keys)), flush=True)


if __name__ == '__main__':
    main()
