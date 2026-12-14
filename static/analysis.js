/* 共享分析面板 v3 — 仿 tsfm.ai/playground
   数值横轴(预测能画到未来); 单条"实际"线 + 不可见段灰底纹; 每模型 P50 + P10-P90 带;
   origin 拖动回测; 默认视图=末尾窗口(历史尾部+预测) */
(function(){
  const GREY = '#666666', ACTUAL = '#333333', COLORS = ['#2f6fed', '#2e9e5b', '#d98a2e'];
function hexRgba(hex, a){
  const h = hex.replace('#', '');
  return `rgba(${parseInt(h.slice(0,2),16)},${parseInt(h.slice(2,4),16)},${parseInt(h.slice(4,6),16)},${a})`;
}
// markArea 在该图表库版本忽略透明度 -> 预先烘进浅色背景
function blend(hex, a){
  const h = hex.replace('#', '');
  const r = Math.round(parseInt(h.slice(0,2),16) * a + 247 * (1 - a));
  const g = Math.round(parseInt(h.slice(2,4),16) * a + 247 * (1 - a));
  const b = Math.round(parseInt(h.slice(4,6),16) * a + 247 * (1 - a));
  return '#' + [r, g, b].map(v => v.toString(16).padStart(2, '0')).join('');
}

  function el(id){ return document.getElementById(id); }

  window.VibAnalysis = function(cfg){
    let series = null, tArr = null, origin = -1, horizon = 64, context = 512;
    let models = [], selected = new Set(), results = {}, timer = null;
    let view = 'chart', viewMode = 'recent';

    const chart = echarts.init(cfg.chartEl);
    if (window.ResizeObserver) new ResizeObserver(() => chart.resize()).observe(cfg.chartEl);

    // ---- 模型卡片 ----
    fetch('/api/models').then(r=>r.json()).then(list=>{
      models = list.map((m,i)=>({...m, color:COLORS[i%COLORS.length]}));
      const p = el(cfg.modelPanelEl);
      if (p) p.innerHTML = models.map(m=>`
        <div class="mcard" id="mcard-${m.key}" data-key="${m.key}">
          <span class="mdot" style="background:${m.color}"></span>
          <span class="mname">${m.name}</span>
          <span class="mmeta">${m.company} · ${m.params} 参数 · ${m.size} · 最多 ${m.max_horizon} 步</span>
        </div>`).join('');
      models.forEach(m=>{
        const c = el('mcard-'+m.key);
        c && c.addEventListener('click', ()=>{
          if (selected.has(m.key)) selected.delete(m.key); else selected.add(m.key);
          if (selected.size === 0) selected.add(m.key);
          models.forEach(x=>{ const cc=el('mcard-'+x.key); cc && cc.classList.toggle('sel', selected.has(x.key)); });
          clampHorizon();
          rerun();
        });
      });
      selected.add(models[0].key);
      models.forEach(m=>{ const cc=el('mcard-'+m.key); cc && cc.classList.toggle('sel', selected.has(m.key)); });
    });

    // ---- 指标 ----
    function modelMetrics(key){
      const d = results[key];
      if (!d || !d.heldout || !d.heldout.length) return null;
      const n = Math.min(d.heldout.length, d.median.length);  // 各模型预测长度可能不同, 按各自实际长度算
      let sa=0, se=0, inb=0;
      for (let i=0; i<n; i++){
        const a = d.heldout[i], p = d.median[i];
        sa += Math.abs(a); se += Math.abs(a-p);
        if (a >= d.q10[i] && a <= d.q90[i]) inb++;
      }
      return {wape: sa>0? se/sa*100 : NaN, mae: se/(n || 1), cov: inb/n*100, n};
    }
    function renderMetrics(){
      const chips = [];
      models.filter(m=>selected.has(m.key)).forEach(m=>{
        const mm = modelMetrics(m.key);
        if (!mm) return;
        chips.push(`<div class="chip"><span style="color:${m.color}">●</span> ${m.name} <b style="font-size:13px">回测命中 ${mm.cov.toFixed(0)}%</b> <span style="color:#666;font-size:12px">（平均误差约为信号幅度的 ${isFinite(mm.wape)?mm.wape.toFixed(0):'—'}%，越小越好）</span></div>`);
      });
      const elapsed = Math.max(...models.filter(m=>selected.has(m.key)&&results[m.key]).map(m=>results[m.key].elapsed||0));
      if (elapsed) chips.push(`<div class="chip">耗时 <b>${elapsed}s</b></div>`);
      cfg.metricsEl.innerHTML = chips.join('');
    }

    // ---- 主图 (数值横轴) ----
    function draw(){
      if (!series) return;
      const n = series.length;
      const o = origin >= 0 ? origin : n-1;
      const seen0 = Math.max(0, o+1-context);
      const ms = models.filter(m=>selected.has(m.key)&&results[m.key]);
      const heldLen = (o < n-1) ? Math.min(horizon, n-o-1) : 0;
      const ser = [];
      // 单条"实际"线 (x 从 0 到 n-1)
      ser.push({name:'实际', type:'line', data:series.map((v,i)=>[i, v]),
        showSymbol:false, lineStyle:{color:ACTUAL,width:2}, z:2, zlevel:1,
        markLine:{silent:true, symbol:'none', symbolSize:0, label:{show:false},
          data:[{xAxis:o, symbol:'none', symbolSize:0, label:{show:false},
                 lineStyle:{color:'#d98a2e',width:1.5,type:'dashed'}}]}});
      // 底色标记: 专用底层系列 (markArea 透明被忽略, 用预烘焙色)
      ser.push({name:'_marks', type:'line', data:[], silent:true, z:0, zlevel:0,
        markArea:{silent:true, label:{show:true, position:'insideTop', fontSize:12},
          data:[
            ...(seen0>0 ? [[{name:'模型不可见', xAxis:0,
              itemStyle:{color:blend('#000000', 0.07)}, label:{color:'#666666', fontSize:12}}, {xAxis:seen0-1}]] : []),
            ...(seen0<o ? [[{name:'模型读取窗口', xAxis:seen0,
              itemStyle:{color:blend('#2f6fed', 0.12)}, label:{color:'#2f6fed', fontSize:12}}, {xAxis:o}]] : []),
            ...(heldLen>0 ? [[{name:'隐藏段(评分)', xAxis:o+1,
              itemStyle:{color:blend('#d98a2e', 0.28)}, label:{color:'#b07a20', fontSize:12}}, {xAxis:o+heldLen}]] : [])
          ]}});
      // 每模型: P10-P90 区间带(custom 逐点矩形, 免疫 dataZoom 与堆叠面积的冲突) + P50 线
      ms.forEach(m=>{
        const d = results[m.key];
        const bc = hexRgba(m.color, 0.3);
        ser.push({name:m.name+' P10-P90', type:'custom', coordinateSystem:'cartesian2d',
          z:1, zlevel:1,
          data:d.median.map((v,i)=>[o+1+i, d.q10[i], d.q90[i]]),
          renderItem:(params, api)=>{
            const x = api.value(0), lo = api.value(1), hi = api.value(2);
            const pLo = api.coord([x, lo]);
            const pHi = api.coord([x, hi]);
            const w = Math.max(1.5, api.size([1, 0])[0] - 0.5);
            const h = Math.max(0.6, pLo[1] - pHi[1]);
            return { type:'rect',
              shape:{ x: pLo[0], y: pHi[1], width: w, height: h },
              style:{ fill: bc } };
          }});
        ser.push({name:m.name+' P50', type:'line', data:d.median.map((v,i)=>[o+1+i, v]),
          showSymbol:false, lineStyle:{color:m.color,width:1.5,opacity:0.9}, z:3, zlevel:1});
      });
      const maxX = Math.max(n-1, o+1+horizon);
      // 视图窗口: 最近(尾部+预测) / 模型输入 / 全部
      let startPct = 0, endPct = 100;
      if (viewMode === 'recent'){
        const win = Math.max(200, context + horizon);
        startPct = Math.max(0, Math.round((n - win) / (maxX + 1) * 100));
      } else if (viewMode === 'input'){
        startPct = Math.max(0, Math.round(seen0 / (maxX + 1) * 100));
        endPct = Math.min(100, Math.round((o + 1 + horizon) / (maxX + 1) * 100));
      } else if (viewMode === 'demo'){
        // 展示视角: 放大到预测重合区(起点前96点~预测末端)
        const L = Math.min(o + 1, 96);
        startPct = Math.max(0, Math.round((o + 1 - L) / (maxX + 1) * 100));
        endPct = Math.min(100, Math.round((o + 1 + horizon) / (maxX + 1) * 100));
      }
      const opts = {
        animation:false,
        legend:{show:true, textStyle:{color:'#666666', fontSize:12}, top:2, left:10,
          data:['实际', ...ms.map(m=>m.name+' P50')]},
        grid:{left:50,right:14,top:30,bottom:36},
        tooltip:{trigger:'axis', formatter:tooltipFmt, backgroundColor:'#ffffff', borderColor:'#e6e6e6', textStyle:{color:'#262626'}},
        xAxis:{type:'value', min:0, max:maxX, axisLabel:{color:GREY,fontSize:12, formatter:v=>Math.round(v)},
          splitLine:{lineStyle:{color:'#ececec'}}},
        yAxis:{type:'value', scale:true, axisLabel:{color:'#666666',fontSize:12},
          splitLine:{lineStyle:{color:'#ececec'}}},
        dataZoom:[{type:'inside', start:startPct, end:endPct},
                  {type:'slider', height:16, bottom:4, start:startPct, end:endPct,
                   borderColor:'#e6e6e6', backgroundColor:'#f2f2f2', fillerColor:'rgba(0,0,0,0.10)'}],
        series: ser
      };
      chart.setOption(opts, true);
    }
        function tooltipFmt(params){
      if (!params || !params.length) return '';
      const firstX = Array.isArray(params[0].value) ? params[0].value[0] : params[0].dataIndex;
      const xi = Math.round(firstX);
      let s = `<b>${tArr && tArr[xi]!=null ? (tArr[xi]+' ms') : ('第 '+(xi+1)+' 个点')}</b>`;
      const o = origin >= 0 ? origin : series.length-1;
      const done = new Set();
      params.forEach(p=>{
        const name = p.seriesName;
        if (!name || name === '_marks' || done.has(name)) return;
        done.add(name);
        const x = Array.isArray(p.value) ? p.value[0] : p.dataIndex;
        if (name === '实际'){
          const v = Array.isArray(p.value) ? p.value[1] : p.value;
          const held = x > o;
          s += `<br>${held?'实际值（回测隐藏段）':'实际值'}: <b>${fmt(v)}</b>`;
        } else if (name.endsWith('P50')){
          const nm = name.replace(' P50','');
          const m = models.find(x=>x.name===nm);
          const d = m ? results[m.key] : null;
          const k = x - (o+1);
          if (d && k>=0 && k<d.median.length)
            s += `<br>${nm} 预测中值 P50: <b>${fmt(d.median[k])}</b>`;
        } else if (name.endsWith('P10-P90')){
          const nm = name.replace(' P10-P90','');
          const m = models.find(x=>x.name===nm);
          const d = m ? results[m.key] : null;
          const k = x - (o+1);
          if (d && k>=0 && k<d.median.length)
            s += `<br>${nm} 80%预测区间: <b>[${fmt(d.q10[k])} ~ ${fmt(d.q90[k])}]</b>`;
        }
      });
      return s;
    }

    // ---- 推理 ----
    function rerun(){
      if (!series || selected.size===0) return;
      const n = series.length;
      const o = origin >= 0 ? origin : n-1;
      const ctx = series.slice(Math.max(0, o+1-context), o+1);
      const held = (o < n-1) ? series.slice(o+1, Math.min(o+1+horizon, n)) : [];
      cfg.statusEl.textContent = held.length ? '正在回测：模型只看到虚线左边的数据，右边它不知道…' : '预测中…';
      const jobs = models.filter(m=>selected.has(m.key)).map(m=>
        fetch('/api/forecast_json', {method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({series:ctx, horizon, context:Math.min(context, ctx.length), model:m.key})})
        .then(r=>r.json()).then(d=>{ results[m.key] = {...d, heldout:held}; })
        .catch(e=>{ cfg.statusEl.textContent = '预测失败，请稍后重试（' + e.message + '）'; }));
      Promise.all(jobs).then(()=>{
        const scoring = held.length > 0;
        const parts = models.filter(m=>selected.has(m.key)).map(m=>{
          const mm = modelMetrics(m.key);
          if (scoring && mm) return `${m.name}: WAPE ${isFinite(mm.wape)?mm.wape.toFixed(1)+'%':'—'} · 覆盖 ${mm.cov.toFixed(0)}%`;
          return `${m.name}: 已预测 ${horizon} 步`;
        });
        cfg.statusEl.textContent = (scoring?
          `正在回测：虚线右边 ${held.length} 点是模型没见过的考场，灰色真实线就是答卷答案。`:'') + ' ' + parts.join(' | ');
        draw(); renderMetrics(); renderTable();
      });
    }
    function schedule(){ clearTimeout(timer); timer = setTimeout(rerun, 500); }

    // ---- 表格 ----
    // 数值格式：按量级自适应小数位（≥100:0位 / ≥10:1位 / ≥1:2位 / <1:3位），避免假精度
    function fmt(v){
      if (v == null || !isFinite(v)) return '—';
      const a = Math.abs(v);
      const d = a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3;
      return v.toFixed(d);
    }
    function renderTable(){
      const t = el(cfg.tableEl);
      if (!t) return;
      const show = (view==='table' && series);
      t.style.display = show ? 'block' : 'none';
      cfg.chartEl.style.display = show ? 'none' : 'block';
      if (!show) return;
      const n = series.length;
      const o = origin >= 0 ? origin : n-1;
      const ms = models.filter(m=>selected.has(m.key)&&results[m.key]);
      const head = `<tr><th>${tArr?'时间(ms)':'采样点'}</th><th>实际</th>${ms.map(m=>`<th colspan="3" style="color:${m.color}">${m.name} P10 · P50 · P90</th>`).join('')}</tr>`;
      const rows = [];
      const start = Math.max(0, o-30);
      for (let i=start; i<n; i++){
        const p = i-o-1, held = i>o;
        const cell = ms.map(m=>{ const d=results[m.key];
          return p>=0&&p<d.median.length? `<td>${fmt(d.q10[p])}</td><td>${fmt(d.median[p])}</td><td>${fmt(d.q90[p])}</td>`:`<td></td><td></td><td></td>`; }).join('');
        rows.push(`<tr${held?' style="background:rgba(255,170,60,0.12)"':''}><td>${tArr&&tArr[i]!=null?tArr[i]:i}</td><td class="${held?'held':''}">${fmt(series[i])}</td>${cell}</tr>`);
      }
      t.innerHTML = `<table>${head}${rows.join('')}</table>`;
    }

    // ---- 导出 ----
    function exportPNG(){
      const url = chart.getDataURL({type:'png', pixelRatio:2, backgroundColor:'#f7f7f7'});
      const a = document.createElement('a'); a.href = url; a.download = 'forecast.png'; a.click();
    }
    function exportCSV(){
      const n = series.length, o = origin>=0?origin:n-1;
      const ms = models.filter(m=>selected.has(m.key)&&results[m.key]);
      let csv = 'time,actual,' + ms.map(m=>`${m.name}_p10,${m.name}_p50,${m.name}_p90`).join(',') + '\n';
      for (let i=0;i<n;i++){
        const p = i-o-1;
        const cells = ms.map(m=>{ const d=results[m.key];
          return p>=0&&p<d.median.length? `${fmt(d.q10[p])},${fmt(d.median[p])},${fmt(d.q90[p])}` : ',,';
        }).join(',');
        csv += `${tArr&&tArr[i]!=null?tArr[i]:i},${series[i]},${cells}\n`;
      }
      const blob = new Blob([csv], {type:'text/csv'});
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'forecast.csv'; a.click();
    }

    // ---- origin 拖动/键盘 ----
    chart.getZr().on('mousedown', ()=>{ chart.getZr().setCursorStyle('ew-resize'); });
    chart.getZr().on('mousemove', e=>{
      if (e.buttons !== 1 || !series) return;
      const p = chart.convertFromPixel({seriesIndex:0}, [e.offsetX, e.offsetY]);
      if (p && p[0] >= 0 && p[0] < series.length){
        const idx = Math.round(p[0]);
        if (idx !== origin){ origin = idx; draw(); schedule(); }
      }
    });
    chart.getZr().on('mouseup', ()=>{ chart.getZr().setCursorStyle('default'); });
    document.addEventListener('keydown', e=>{
      if (!series) return;
      const n = series.length;
      if (e.key === 'End'){ origin = -1; draw(); rerun(); return; }
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      const step = e.shiftKey ? 10 : 1;
      const o = origin >= 0 ? origin : n-1;
      const no = Math.max(0, Math.min(n-1, o + (e.key==='ArrowRight'? step : -step)));
      if (no !== o){ origin = no; draw(); schedule(); }
    });

    // ---- 控件 ----
    function updOriginInd(){
      const ind = el(cfg.originIndEl);
      if (!ind) return;
      if (!series){ ind.textContent = ''; return; }
      ind.textContent = (origin >= 0) ? `第 ${origin+1} 点（回测中）` : '最后一点';
    }
    const hEl = el(cfg.horizonEl), cEl = el(cfg.contextEl);
    // 各模型预测上限不同(Chronos 64 步 / Timestral 32 步): 选中模型变化时把滑条收到最短上限, 保证各线等长
    function minMaxH(){
      const ms = models.filter(m=>selected.has(m.key));
      return ms.length ? Math.min(...ms.map(m=>m.max_horizon || 64)) : 64;
    }
    function clampHorizon(){
      const cap = minMaxH();
      if (horizon > cap) horizon = cap;
      if (hEl){ hEl.max = cap; hEl.value = Math.min(+hEl.value, cap); }
      const v = el(cfg.horizonVal); if (v) v.textContent = horizon;
    }
    hEl && hEl.addEventListener('input', ()=>{ horizon = Math.min(+hEl.value, minMaxH()); el(cfg.horizonVal).textContent = horizon; schedule(); });
    cEl && cEl.addEventListener('input', ()=>{ context = +cEl.value; const v = el(cfg.contextVal); v.textContent = context + (context>=512?'（自动）':''); schedule(); });
    el(cfg.useLastEl) && el(cfg.useLastEl).addEventListener('click', ()=>{ origin = -1; updOriginInd(); draw(); rerun(); });
    el(cfg.runEl) && el(cfg.runEl).addEventListener('click', rerun);
    el(cfg.tableToggleEl) && el(cfg.tableToggleEl).addEventListener('click', ()=>{
      view = view==='chart'?'table':'chart';
      el(cfg.tableToggleEl).textContent = view==='chart'?'表格':'图表';
      renderTable();
    });
    el(cfg.pngEl) && el(cfg.pngEl).addEventListener('click', exportPNG);
    el(cfg.csvEl) && el(cfg.csvEl).addEventListener('click', exportCSV);
    const vwBtns = [['recent', cfg.recentEl], ['input', cfg.inputEl], ['all', cfg.allEl]];
    function setViewMode(m){
      viewMode = m;
      vwBtns.forEach(([k, id])=>{ const b = el(id); b && b.classList.toggle('on', k===m); });
      draw();
    }
    vwBtns.forEach(([k, id])=>{
      const b = el(id);
      b && b.addEventListener('click', ()=>setViewMode(k));
    });
    setViewMode('recent');

    return {
      load(y, label, t, presetOrigin, presetModel){
        series = y; tArr = t || null; results = {};
        // 展示案例: 用策展好的起点; 否则默认 = 末尾往前 horizon 步, 预测线压在已有数据上做重合对比
        if (typeof presetOrigin === 'number' && presetOrigin >= 0 && presetOrigin < y.length - 1)
          origin = presetOrigin;
        else
          origin = (y.length > horizon + 8) ? y.length - 1 - horizon : -1;
        // 展示案例: 用策展时选定的模型
        if (presetModel && models.some(m=>m.key===presetModel)){
          selected = new Set([presetModel]);
          models.forEach(m=>{ const cc=el('mcard-'+m.key); cc && cc.classList.toggle('sel', selected.has(m.key)); });
        }
        if (typeof presetOrigin === 'number') setViewMode('demo');  // 展示案例: 放大到预测重合区
        clampHorizon();
        if (cfg.seriesLabel) cfg.seriesLabel.textContent = label || '';
        hEl && hEl.dispatchEvent(new Event('input'));
        cEl && cEl.dispatchEvent(new Event('input'));
        updOriginInd();
        chart.resize();
        draw(); rerun();
      },
      currentSeries(){ return series; },
      currentOrigin(){ return origin >= 0 ? origin : (series ? series.length - 1 : -1); },
      rerun
    };
  };
})();
