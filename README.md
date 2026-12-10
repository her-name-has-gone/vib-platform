# vib-platform

振动时序分析平台：预测（回测）、数据集浏览与**波形相似检索**三合一。参考 TSFM 时序基础模型社区站（tsfm.ai）的 Playground 交互设计，服务自有与开源振动数据的展示与分析。

## 功能

- **Playground**：上传 CSV 或选内置示例 → 多模型预测对比（P50 中值线 + P10~P90 置信带），拖动"预测起点"虚线做回测（隐藏段自动评分：WAPE / MAE / 覆盖率）
- **模型库**：Chronos-Bolt Tiny/Mini（Amazon，最多预测 64 步）、Timestral 5M/28M（Mistral，最多 32 步），服务器端推理
- **数据展示**：12 个振动数据集（自有路试数据 + 11 个开源基准：CWRU、XJTU-SY、IMS、Paderborn、PRONOSTIA、MFPT、SEU、PHM2009、PHM-Vibench、JNU、KAIST），每个数据集自动展示"高覆盖率"精选回测案例；案例侧栏 + 数据集说明面板 + CSV 上传分析
- **相似波形检索**：给一段波形（当前展示段或上传 CSV），在全部数据集案例中做 z 归一化滑动互相关匹配，按相似度排名，上下对比窗口 + 一键跳到匹配段落
- 视图切换（最近/模型输入/全部）、表格视图、PNG/CSV 导出

## 技术栈

- 后端：FastAPI + uvicorn（`app.py`），推理用 transformers/chronos-forecasting（Chronos-Bolt）与 onnxruntime（Timestral）
- 前端：原生 JS + ECharts 5（自托管），浅色主题
- 相似检索：z 归一化 + scipy `fftconvolve` 滑动互相关（模板匹配），逐偏移窗口能量归一化

## 运行

```bash
pip install -r requirements.txt
python app.py          # 默认 0.0.0.0:8900，按需修改 app.py 底部端口
```

- 首次选某模型时会自动下载权重（hf-mirror 可用；服务器网络受限时需先手动下载到 `models/`）
- 数据集浏览文件放在 `datasets/<KEY>/` 下（`datasets.json` 定义 12 个数据集及案例加载规则；本仓库不含数据文件）
- Timestral 需要其官方源码目录（`timestral_engine.py` 内 `BASE` 指向处）与 ONNX 权重
- 每个数据集"自动展示"的精选案例在 `showcase.json`（由 `curate_v3.py` 生成：多次采样取悲观覆盖率 ≥85%，再挑隐藏段波动最大的段落）

## 目录

```
app.py                 后端主程序（数据集案例加载、预测、相似检索）
timestral_engine.py    Timestral ONNX 推理封装
datasets.json          12 个数据集的元信息与说明
static/                前端（index/datasets/models 页 + analysis.js 图表内核）
curate_v3.py           展示案例策展脚本
开源振动数据集清单.md   数据集调研清单
```
