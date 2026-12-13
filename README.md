# PatchTST-Anomaly

> 用 **PyTorch + PatchTST（Transformer）+ Embedding** 做的多变量时间序列**无监督异常检测** demo：
> 干净数据自监督训练 → 重构误差打分 → 干净数据校准 → 阈值判定 → 指标 / 图表 / 报告一条龙。

一句话讲清楚原理：**让模型学会"正常时序长什么样"，凡是它重构不好的时间段，就可能是异常。**

---

## 目录

- [1. 快速开始](#1-快速开始)
- [2. 效果预览](#2-效果预览)
- [3. 方法：PatchTST 自编码器](#3-方法patchtst-自编码器)
- [4. 异常打分流程（重点）](#4-异常打分流程重点)
- [5. 项目结构](#5-项目结构)
- [6. 命令行用法](#6-命令行用法)
- [7. 配置说明](#7-配置说明)
- [8. 用自己的数据](#8-用自己的数据)
- [9. 评估指标与常见坑](#9-评估指标与常见坑)
- [10. 推理 / 部署](#10-推理--部署)
- [11. 测试](#11-测试)
- [12. FAQ](#12-faq)
- [13. 参考](#13-参考)
- [14. 网页版 Dashboard](#14-网页版-dashboard)

---

## 1. 快速开始

```bash
# 1) 安装依赖（CPU 版即可跑通 demo；GPU 版见 requirements.txt 注释）
pip install -r requirements.txt

# CPU-only 环境若默认装到了体积很大的 CUDA 版，可改用：
#   pip install torch --index-url https://mirrors.aliyun.com/pytorch-wheels/cpu
#   pip install numpy pandas matplotlib pyyaml scipy
#
# GPU 版（阿里云 cu132 镜像，CUDA 12.x 请换成 cu121/cu124）：
#   pip install torch --index-url https://mirrors.aliyun.com/pytorch-wheels/cu132
#   pip install -r requirements.txt

# 2) 自检（推荐第一次先跑，确认环境/数据/模型都正常）
python scripts/smoke_test.py

# 3) 一键 demo：合成数据 -> 训练 -> 检测 -> 指标 + 图 + 报告
python -m patchtst_anomaly demo

# 4) 或者：在浏览器里点按钮跑（推荐先看效果）
python -m patchtst_anomaly web
#    Windows 也可以直接双击 start_web.bat
```

产物在 `runs/demo/`：

```
runs/demo/
├── report.md              # ★ 自动生成的完整实验报告（先看这个）
├── config.yaml            # 本次运行的全部超参（可复现）
├── summary.json           # 指标 + 阈值 + 报警区间 + 产物路径
├── predictions.csv        # 逐点：时间、异常分、是否报警、标签、逐通道分数
├── plots/
│   ├── overview.png       # 原始序列 + 逐通道分数热力图 + 聚合分数
│   ├── anomaly_cases.png  # 把最大的几条异常放大对比（最有解释力）
│   ├── score_distribution.png
│   ├── training_curves.png
│   └── embeddings_pca.png # patch embedding 的 PCA 投影
└── checkpoints/
    ├── best.pt            # 训练最优权重
    ├── final.pt           # ★ 完整 checkpoint（含归一化/校准/阈值，可直接推理）
    └── model_scripted.pt  # TorchScript（部署用）
```

CPU 上默认配置约 1~3 分钟；`--quick` 可压到几十秒：

```bash
python -m patchtst_anomaly demo --quick --epochs 6
```

---

## 2. 效果预览

demo 会自动生成 5 张图（下面的文件名对应 `runs/demo/plots/`）：

| 图 | 说明 |
| --- | --- |
| `overview.png` | 前 4 个通道的原始曲线（红色阴影 = 真实异常）+ 全通道分数热力图 + 聚合分数与阈值 |
| `anomaly_cases.png` | 按异常时长挑最长的 3 条，左边是原始信号、右边是同一区间的异常分，能直接看出是"尖峰/漂移/方差突变/波形畸变"中的哪一种被抓住了 |
| `score_distribution.png` | 正常点 vs 异常点的分数分布（对数纵轴）+ 异常点分数排序，用来看阈值切得是否合理 |
| `training_curves.png` | 训练/验证重构损失（对数轴）、学习率、单 epoch 耗时 |
| `embeddings_pca.png` | 每个窗口的 patch embedding 做 PCA 后在 2D 上散点，正常窗口应当聚成一团、异常窗口偏出去 |

> 本环境不方便附带真实训练产物，跑一遍 `demo` 就会生成全部图片。

---

## 3. 方法：PatchTST 自编码器

### 3.1 整体结构

```
x (B, C, L)                     多变量窗口，L = 336，C = 8
  │  reshape -> (B*C, 1, L)     通道独立：每个通道当单变量序列，共享同一套权重
  ▼
Patching   P=24, S=12           -> (B*C, N, 24)      N = (L-P)//S + 1 = 27
  ▼
Linear(24 -> 128)               -> (B*C, N, 128)     ★ patch embedding
  + 可学习位置编码 (1, N, 128)
  ▼
Transformer Encoder             -> (B*C, N, 128)     3 层、8 头、pre-norm、GELU
  ▼
LayerNorm + Linear(128 -> 24)   -> (B*C, N, 24)
  ▼
average-fold（重叠 patch 加权平均）
  ▼
x_hat (B, C, L)                 重构结果，逐点误差用于打分
```

对应代码：`patchtst_anomaly/model.py`。

### 3.2 三个关键设计

**① Patching（把序列切成"词"）**
把长度 `L` 的序列按窗口 `P`、步长 `S` 切成 `N` 个 patch。Transformer 处理 `N` 个 token 的复杂度是 `O(N²)`，
patching 让 `N = L/P`，比逐点 attention 便宜一个量级；同时一个 patch 内的局部形状被保留，
`P` 也决定了模型"看不见"多快的振荡——**异常若表现为高频毛刺，`P` 不应太大**。

**② Embedding + 位置编码**
`Linear(P → d_model)` 把每个 patch 映射成向量（这就是 patch embedding，可以拿去做 PCA / 聚类 / 检索）；
再加**可学习的位置编码**，让模型知道"第几个 patch"，从而建模 patch 间的时间依赖。

**③ Channel-independent（通道独立）**
多变量序列先拆成 `C` 条单变量序列，**共享同一套 Transformer 权重**分别编码，最后再拼回 `C` 个通道。
好处：
- 参数量与通道数无关，换通道数不用改模型；
- 每个通道的异常不会"串"到别的通道；
- 天然支持通道数变化 / 缺失通道。

### 3.3 训练目标

只在**干净数据**上做自重构，损失是逐点 MSE（可选加一阶差分平滑正则）：

```python
loss = MSE(model(x), x) + smoothness_weight * MSE(Δmodel(x), Δx)
```

配合：AdamW、OneCycleLR、梯度裁剪、**EMA（指数滑动平均）**、按验证集 MSE 早停。
验证集也是干净数据——验证损失下降说明模型越来越懂"正常"。

---

## 4. 异常打分流程（重点）

```
每个测试窗口 ──► 重构 ──► 逐点平方误差 e[t,c] ──► 用干净校准集做逐通道 z-score
                                                        │
                                          z[t,c] = (e[t,c] - μ_c) / σ_c
                                                        ▼
                                    通道聚合（max / mean / topk） ──► s[t]
                                                        ▼
                                            平滑（默认 5 点尾随平均，因果）
                                                        ▼
                                        s[t] >= 阈值 ? 报警 : 正常
```

具体实现在 `scoring.py`，四步各有讲究：

1. **重叠滑窗 + 加权平均**（`overlap_add`）
   推理时用步长 `stride=28` 的滑窗扫过整条序列，每个点会被约 12 个窗口覆盖，取平均。
   比"不重叠切块"更平滑、不会在块边界出现分数跳变。代价是推理量约为 `L/stride` 倍。
2. **逐通道 z-score**（`ChannelCalibration`）
   有的通道天生难重构（噪声大），误差绝对值天然高。用干净校准集统计每个通道误差的 `μ_c, σ_c`，
   归一化后各通道才可比，聚合才有意义。
3. **通道聚合**
   `max` 最敏感（单通道异常也能抓到，推荐默认）；`mean` 更稳但会漏单通道小异常；`topk` 折中。
4. **平滑（默认 trailing）**
   尾随平均只用到当前及历史点，**可以直接用于在线检测**；想离线追求更准的边界可以改 `centered`。

### 阈值怎么选？

干净数据上正常点的分数分布是已知的，所以阈值可以由**目标误报率**反推：

| 方法 | 配置 | 含义 |
| --- | --- | --- |
| `quantile`（默认） | `threshold_quantile: 0.995` | 取干净分数 99.5% 分位，约 0.5% 误报率，简单可解释 |
| `pot` | `pot_quantile: 0.98, pot_risk: 1e-3` | 极值理论：对分数尾部拟合 GPD，外推目标误报率对应的阈值，适合"极端事件"场景 |
| `best_f1` | 需要标签 | 有监督调参口径；**demo 里只作为"排序质量上限"参考** |

> `best_f1` 在真实无监督场景**不可用**（没有测试标签），本项目在 `threshold_source=calib` 时会自动回退到 quantile，
> 并在报告里把 best-F1 单独标成"参考上限"。

---

## 5. 项目结构

```
patchtst-anomaly/
├── patchtst_anomaly/
│   ├── config.py       # 所有超参的 dataclass + YAML/JSON 加载 + 命令行覆盖
│   ├── data.py         # 合成数据（趋势+季节+相关噪声+4 类异常）、CSV/NPZ 读取
│   ├── normalization.py# 逐通道 z-score 归一化（不依赖 torch）
│   ├── dataset.py      # 滑窗 Dataset、重叠窗口
│   ├── model.py        # PatchEmbedding / PatchDecoder / PatchTSTAutoencoder / EMA
│   ├── trainer.py      # 训练循环、AMP、OneCycle、EMA、早停、checkpoint、TorchScript
│   ├── scoring.py      # 通道校准、z-score、聚合、平滑、overlap-add、阈值选择
│   ├── metrics.py      # 点级/区间级/PA-F1、AUC-ROC、AUC-PR、POT、延迟
│   ├── inference.py    # AnomalyDetector：加载 checkpoint、打分、报警区间、导出 CSV
│   ├── pipeline.py     # 端到端编排（run_demo / run_fit / run_from_csv）
│   ├── viz.py          # 5 张图（自动找中文字体，找不到自动用英文）
│   ├── report.py       # Markdown 报告 + 终端摘要
│   ├── markdown_lite.py# 极简 Markdown -> HTML（网页里渲染报告）
│   ├── web.py          # ★ 本地 Web Dashboard：任务编排 + HTTP API（不依赖 torch）
│   ├── webui/          # ★ 前端：index.html / style.css / app.js（零外部依赖）
│   ├── cli.py          # demo / fit / predict / tune / web 子命令
│   ├── __main__.py     # 使 `python -m patchtst_anomaly` 生效
│   └── utils.py        # seed、设备、JSON、计时、History
├── configs/
│   ├── default.yaml    # 默认配置（带注释，和 Config 默认值一致）
│   └── quick.yaml      # 快速验证配置
├── scripts/
│   ├── smoke_test.py   # 一键自检（环境/数据/模型/端到端）
│   ├── selfcheck.py    # 静态检查：相对导入、self 属性、调用签名（无需 torch）
│   ├── run_tests_lite.py # 无 pytest 环境下的兜底测试运行器
│   ├── ui_smoke.js     # 无浏览器环境下用 DOM 桩验证网页渲染逻辑（Node）
│   └── make_example_csv.py # 生成 fit/predict 用的示例 CSV
├── tests/              # pytest 单测 + 端到端集成测试
├── requirements.txt
└── pyproject.toml
```

---

## 6. 命令行用法

### `demo`：合成数据一键跑通

```bash
python -m patchtst_anomaly demo
python -m patchtst_anomaly demo --quick                    # 小配置，几十秒
python -m patchtst_anomaly demo --epochs 60 --lr 5e-4
python -m patchtst_anomaly demo --threshold pot --quantile 0.99
python -m patchtst_anomaly demo --config configs/quick.yaml --out runs --run-name exp1
```

### `fit`：真实数据训练 + 评估

```bash
python scripts/make_example_csv.py     # 先生成示例 CSV（可选）

python -m patchtst_anomaly fit \
    --train data/train.csv --test data/test.csv \
    --time-col timestamp --label-col is_anomaly \
    --value-cols sensor_0,sensor_1,sensor_2,sensor_3 \
    --out runs/csv_demo
```

- `--train` 应当尽量**干净**（无异常）；内部会再按 `calib_ratio` 切成训练段 + 校准段。
- `--label-col` 可不给：此时不计算 F1/AUC，只输出报警结果。
- 也支持 `.npz`（键名 `values`，可选 `time` / `label`）。

### `predict`：加载 checkpoint 给新数据打分

```bash
python -m patchtst_anomaly predict \
    --ckpt runs/demo/checkpoints/final.pt \
    --csv data/new.csv --time-col timestamp \
    --out runs/predict_demo
```

输出 `runs/predict_demo/predictions.csv`（时间、分数、是否报警、报警区间 id）与 `predictions_alerts.json`。

### `tune`：小网格搜索

```bash
python -m patchtst_anomaly tune --trials 6 --quick
```

依次尝试不同 `patch_len / d_model / 聚合方式`，结果排序写入 `runs/tune_results.json`。

---

## 7. 配置说明

配置系统是 dataclass + YAML（`config.py` 为唯一事实来源），支持点号覆盖：

```python
from patchtst_anomaly import load_config
cfg = load_config("configs/default.yaml", overrides={"model.d_model": 64, "train.epochs": 10})
```

最常调的参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `data.context_len` | 336 | 输入窗口长度。至少覆盖 2~3 个主周期；必须是 `patch_len` 的整数倍 |
| `model.patch_len` / `patch_stride` | 24 / 12 | patch 长度 / 起点间隔。越短越敏感于高频异常；必须 < `context_len` |
| `model.d_model` / `n_heads` / `n_layers` | 128 / 8 / 3 | 模型容量。数据少就调小（如 64 / 4 / 2） |
| `train.epochs` | 40 | 有早停，稍大一点无妨 |
| `train.ema` | true | 权重滑动平均，通常能降误报 |
| `score.aggregation` | max | 通道聚合；只想抓"多通道同时异常"时用 mean |
| `score.stride` | 28 | 推理滑窗步长。越小越平滑但越慢 |
| `score.threshold_method` | quantile | 阈值策略，见上一节 |
| `score.threshold_quantile` | 0.995 | 目标误报率 = 1 - q |

---

## 8. 用自己的数据

### 8.1 数据格式

CSV（推荐）：

```csv
timestamp,sensor_0,sensor_1,sensor_2,is_anomaly
2024-01-01 00:00:00,10.2,3.4,0.88,0
2024-01-01 00:01:00,10.4,3.3,0.90,0
...
```

- 时间列可选（`--time-col`）；没有时用等间隔序号；
- 值列必须是数值（`--value-cols` 不传则自动选所有数值列）；
- 标签列选填（`--label-col`），有标签才能算 F1/AUC；
- 缺失值会自动线性插值，`inf` 会被替换。

### 8.2 三步走

```bash
# 1) 只用干净数据训练 + 校准
python -m patchtst_anomaly fit --train clean_2023.csv --test recent_2024.csv \
    --time-col ts --out runs/prod

# 2) 看报告里的阈值与报警区间，确认误报率可接受
#    （关键看 report.md 的“报警区间”和 plots/overview.png）

# 3) 上线：用 final.pt 对新数据滚动打分
python -m patchtst_anomaly predict --ckpt runs/prod/checkpoints/final.pt --csv today.csv --time-col ts
```

### 8.3 数据量参考

| 数据量 | 建议 |
| --- | --- |
| < 5k 点 | 缩小模型（`d_model=64, n_layers=2`），`patch_len=16`，适当提高 `dropout` |
| 5k ~ 100k 点 | 默认配置即可，`train.epochs=30~50` |
| > 100k 点 | 调大 `batch_size`，`WindowDataset(stride=...)` 可降采样训练窗口 |

> 经验：**训练数据必须覆盖你要检测的"正常"工况**（白天/夜间、工作日/周末、不同负载）。
> 如果某个工况从没在训练集出现过，它会被判成异常——这是重构类方法的固有限制。

---

## 9. 评估指标与常见坑

### 9.1 指标口径

| 指标 | 口径 | 何时看 |
| --- | --- | --- |
| Point F1 | 逐点 P/R/F1 | 最严格 |
| **PA-F1**（point-adjust） | 真实异常段里只要有一个点被检出，整段算命中 | 论文常报，**偏乐观** |
| Range F1 | 以"异常事件"为单位，预测区间覆盖真实区间 ≥60% 才算命中 | 贴近工单/告警 |
| AUC-ROC / AUC-PR | 只依赖分数排序，不依赖阈值 | 评估模型本身好不好 |

本项目报告会**同时给出** Point F1、PA-F1、Range F1、AUC，建议以后两者为主。
`point_adjust` 的问题可参考 [9.2](#92-为什么-point-adjust-会高估)。

### 9.2 为什么 point-adjust 会高估

把一个长长的真实异常段里的**一个点**检出来，PA 协议就认为整段都检出了，
于是 Recall 轻易接近 1，F1 虚高。工程上更合理的做法是看"事件级"是否命中、以及首次报警延迟（`latency`）。

### 9.3 数据泄漏

- **归一化统计量只能用训练段**（本项目已保证）；
- **阈值只能用干净校准集**（`calib` 段），不能用测试集标签搜出来的 best-F1；
- **验证集/校准集要与训练集时间上分开**，不能随机打乱，否则模型见过"未来"。

### 9.4 为什么阈值不能拍脑袋

异常分是 z-score 尺度，不同数据、不同模型、不同通道聚合方式下分布完全不同。
必须用干净数据的分位数 / POT 反推，才能把"误报率"控制住。

---

## 10. 推理 / 部署

### 10.1 Python API（3 行）

```python
import numpy as np
from patchtst_anomaly import AnomalyDetector

det = AnomalyDetector.from_checkpoint("runs/demo/checkpoints/final.pt", device="cpu")
result = det.score(values)            # values: (T, C) 原始量纲，T 需 >= context_len
print(det.threshold, result.predictions.sum(), result.scores[-5:])
```

`final.pt` 里已经带上了 `model_state / model_config / normalizer / calibration / threshold`，
**不需要**再传配置或训练代码，适合打包给工程侧。

### 10.2 流式 / 在线

- 默认 `smooth_mode=trailing`，打分是**因果**的，可以逐点增量计算；
- 线上可以滚一个长度 `L` 的缓冲区，每 `stride` 个点跑一次模型，把新产生的点写入分数流；
- 阈值是常量，直接比较即可；建议再加一层"连续 N 点超阈值才报警"的业务过滤（本项目 `smooth_window` 起类似作用）。

### 10.3 TorchScript

`runs/demo/checkpoints/model_scripted.pt` 可以用 `torch.jit.load` 在 C++ 环境加载（只含前向，不含打分逻辑）。

### 10.4 性能

| 环节 | CPU | GPU |
| --- | --- | --- |
| 训练（默认配置，40 epochs） | 1~3 min | 20~60 s |
| 推理（20160 点 × 8 通道） | ~2 s | < 0.5 s |

---

## 11. 测试

```bash
pytest tests/ -v                    # 全部（需要 torch + matplotlib）
pytest tests/test_metrics.py -v     # 纯 numpy，最快
pytest tests/ -v -m "not slow"      # 跳过慢的端到端

# 没有 pytest 时的兜底：
python scripts/run_tests_lite.py           # 只跑不需要 torch 的测试
python scripts/selfcheck.py                # 静态检查（导入/属性/调用签名）
```

测试覆盖：配置校验、数据生成与可复现性、异常区间不重叠、切窗与归一化、指标（含 POT / AUC 并列分数）、
打分与阈值、模型前向（含通道独立、average-fold 恒等性）、EMA、端到端产物与 checkpoint 往返、
Web API（Markdown 渲染、路径穿越防护、进度解析、HTTP 接口）。

网页层的 JS 也有一层无浏览器冒烟测试（需要 Node）：

```bash
python -m patchtst_anomaly web --port 8765 --no-browser &
node scripts/ui_smoke.js http://127.0.0.1:8765
```

---

## 12. FAQ

**Q：为什么不用 Masked Patch Prediction 预训练？**
PatchTST 原论文是"预训练 + 下游微调"的两阶段做法。异常检测没有下游标签，直接用重构目标更简单、也足够。
如果你有大量无标签数据，可以先做 mask 预训练再在本项目里接重构微调，代码上只需改 `model.forward` 的输入处理。

**Q：为什么异常分要做 z-score 而不是直接用 MSE？**
各通道量纲/噪声/可重构性差异极大，直接聚合会被"大数值通道"主导。z-score 让每个通道对总分贡献可比。

**Q：报警总是比真实异常晚几个点？**
正常现象。原因：①平滑窗口；②重叠窗口平均；③异常刚发生时上下文仍像正常。
可以通过减小 `smooth_window` / `stride`、缩短 `patch_len` 来改善，代价是误报可能上升。

**Q：能不能有监督训练（拿已知异常当负样本）？**
可以，但就不是这个 demo 的设定了。工业场景里异常样本极少且类型不全会导致模型只认见过的异常；
重构类无监督方法泛化更好。本项目留了 `best_f1` 阈值和区间级指标，方便你在有标签时评估。

**Q：显存不够？**
降 `batch_size` / `d_model` / `context_len`；通道独立的设计让显存主要随 `batch × C × N × d_model` 增长。

**Q：中文图里是方块？**
`viz.configure_matplotlib()` 会自动找系统里的中文字体（微软雅黑/黑体/Noto CJK 等），找不到就自动切英文标签。

---

## 13. 参考

- PatchTST: *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (ICLR 2023) — [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)
- Anomaly Transformer: *Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy* (ICLR 2022) — [arXiv:2110.02642](https://arxiv.org/abs/2110.02642)
- DCdetector: *Dual Contrastive Representation Learning for Time Series Anomaly Detection* (KDD 2023) — [arXiv:2306.10723](https://arxiv.org/abs/2306.10723)
- *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress* (VLDB 2021) — [arXiv:2009.13807](https://arxiv.org/abs/2009.13807)（关于 point-adjust 的讨论）

---

## 14. 网页版 Dashboard

不想敲命令？直接在浏览器里调参、训练、看结果。

```bash
python -m patchtst_anomaly web                 # 默认 http://127.0.0.1:8765，自动开浏览器
python -m patchtst_anomaly web --port 9000 --no-browser
```

页面能力：

| 区域 | 能做什么 |
| --- | --- |
| 左侧配置 | 选 Python 解释器（自动探测机器上哪些装了 torch）、选预设、调 epochs / 通道数 / 阈值策略 / 分位数 / 异常比例 / 聚合方式 / 平滑窗口 / 随机种子 |
| 运行区 | 实时进度条 + 阶段条（数据→模型→训练→校准→打分→阈值→报告）+ 流式训练日志，可随时停止 |
| 结果区 | 指标卡（F1 / PA-F1 / 区间 F1 / AUC-ROC / AUC-PR / 阈值 / 参考上限）、7 个 Tab（总览 / 异常样本 / 分数分布 / 训练曲线 / Embedding / 报警区间 / 报告） |
| 报警表 | 按峰值分数排序，显示起止时间、时长、峰值分、平均分、是否命中真实异常 |
| 报告 | 把 `report.md` 现场渲染成 HTML（表格/代码块/引用都支持），也能下载原始文件 |
| 已有运行 | 下拉选择任意一次运行（包括用 CLI 跑的）直接查看，不需要重新训练 |

### 14.1 它是怎么跑起来的

```
浏览器  ──HTTP──►  web.py（只依赖标准库 + 配置模块）
                      │  1. 把页面参数写成 runs/<name>/web_config.json
                      │  2. 用你选的 Python 拉起子进程：
                      │     python -m patchtst_anomaly.cli demo --config ...
                      │  3. 流式读子进程 stdout，解析 [train] epoch 3/18 之类更新进度
                      ▼
                 runs/<name>/  ──读完 summary/metrics/alerts/plots──►  浏览器渲染
```

这样设计的好处：

* **Web 服务本身不需要 torch**，没装 torch 也能打开页面（会提示怎么装）；
* 页面上可以切换解释器：比如 DSH 自带 Python 跑服务、你 conda 里的 Python 跑训练；
* 训练在子进程里，**关掉浏览器不会中断**；产物与 CLI 完全一致，可以在两边互相打开。

### 14.2 没装 torch 时

页面顶部会显示「未检测到 torch」，训练按钮禁用，并给出：

```bash
pip install -r requirements.txt        # 或只装 torch: pip install torch
```

装完点右上角 **重新检测**（不需要重启服务），选中带 torch 的解释器即可开跑。

### 14.3 常用参数

| 参数 | 说明 |
| --- | --- |
| `--host 127.0.0.1` | 默认只监听本机；改成 `0.0.0.0` 可局域网访问（无鉴权，慎用） |
| `--port 8765` | 被占用时自动往后找可用端口 |
| `--runs-dir runs` | 结果目录，默认项目下 `runs/`（和 CLI 共用） |
| `--no-browser` | 不自动打开浏览器 |

### 14.4 HTTP API（也可以脚本调用）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/meta` | 解释器探测结果、预设、历史运行、当前任务 |
| GET | `/api/interpreters?refresh=1` | 重新探测 Python / torch |
| POST | `/api/run` | `{python, preset, epochs, channels, threshold, quantile, anomaly_rate, aggregation, smooth, seed}` |
| GET | `/api/job/<id>?since=N` | 增量拉日志 + 状态 + 结果 |
| POST | `/api/cancel` | `{job_id}` 停止任务 |
| POST | `/api/view` | `{run_name}` 打开已有运行 |
| GET | `/api/job/<id>/file?name=plots/overview.png` | 取产物（白名单 + 路径校验） |

### 14.5 排错

| 现象 | 处理 |
| --- | --- |
| 页面提示「未检测到 torch」 | 装依赖后点「重新检测」；确认 `python -c "import torch"` 在同一个解释器里能过 |
| 点开始训练后立即失败 | 看页面上的日志（会显示子进程的 traceback），常见是缺 pandas/matplotlib/pyyaml |
| 端口被占用 | 换 `--port`，或看启动时打印的实际端口 |
| 想清空历史 | 直接删 `runs/` 下对应目录即可 |

> 这是本机开发工具，默认只监听 `127.0.0.1` 且没有登录鉴权，不要直接暴露到公网。


---

MIT License · 仅作学习/演示用途
