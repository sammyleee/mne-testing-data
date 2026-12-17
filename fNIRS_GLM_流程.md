# fNIRS：短通道回归与 first-level GLM

这个文档干嘛用的：用仓库中的 SNIRF fNIRS 记录演示从原始光强、光密度、短通道回归和 MBLL 血红蛋白浓度，到按标注时长生成 block 设计矩阵、运行 GLM 并绘制拓扑图的完整流程。默认在仓库根目录运行。

## 运行代码

先安装依赖：

```bash
python -m pip install mne-nirs
```

将以下代码保存为 Python 脚本，或在仓库根目录的 Notebook 中逐段运行：

```python
from pathlib import Path

import mne
import pandas as pd
import matplotlib.pyplot as plt
from mne.preprocessing.nirs import (
    optical_density,
    beer_lambert_law,
    source_detector_distances,
)
from mne_nirs.signal_enhancement import short_channel_regression
from mne_nirs.statistics import run_glm
from nilearn.glm.first_level import make_first_level_design_matrix
from nilearn.plotting import plot_design_matrix

# 默认使用仓库中的 SNIRF；自己的数据只需改 DATA_PATH。
DATA_FORMAT = "snirf"
DATA_PATH = Path("SNIRF/NIRx/NIRSport2/1.0.3/2021-05-05_001.snirf")

# 也可以改为 "nirx"，并将路径设为 NIRx 记录目录（不是 .hdr 文件）：
# DATA_FORMAT = "nirx"
# DATA_PATH = Path(
#     "NIRx/nirscout/nirx_15_2_recording_w_short/NIRS-2019-08-23_001"
# )
if DATA_FORMAT == "snirf":
    raw = mne.io.read_raw_snirf(DATA_PATH, preload=True, verbose="ERROR")
elif DATA_FORMAT == "nirx":
    raw = mne.io.read_raw_nirx(DATA_PATH, preload=True, verbose="ERROR")
else:
    raise ValueError("DATA_FORMAT 必须是 'snirf' 或 'nirx'")

print(
    f"原始记录：{len(raw.ch_names)} 波长通道，"
    f"{raw.info['sfreq']:.3f} Hz，{raw.n_times} 点，"
    f"{raw.n_times / raw.info['sfreq']:.2f} 秒"
)

# 1. 原始连续波强度 -> 光密度
raw_od = optical_density(raw)

# 2. 按源-探测器距离分短/长通道；距离单位为米，默认短通道阈值为 1 cm
distances = source_detector_distances(raw_od.info)
short_idx = [i for i, distance in enumerate(distances) if distance < 0.01]
long_idx = [i for i, distance in enumerate(distances) if distance > 0.01]
if not short_idx or not long_idx:
    raise RuntimeError(
        "没有同时找到短通道和长通道。请检查探头坐标、源-探测器距离及短通道配置。"
    )
print(f"短通道：{len(short_idx)} 个波长通道；长通道：{len(long_idx)} 个波长通道")

# 3. 在光密度域用短通道回归校正长通道
# short_channel_regression 自动按距离 < max_dist 识别短通道，
# 并将其回归到长通道；短通道自身保留在返回数据中。
raw_od_corrected = short_channel_regression(raw_od, max_dist=0.01)

# 4. 只对校正后的长通道做 MBLL，ppf=0.1
long_names = [raw_od.ch_names[i] for i in long_idx]
raw_hb = beer_lambert_law(
    raw_od_corrected.copy().pick(picks=long_names),
    ppf=0.1,
)
print(f"MBLL 后的长通道 Hb 数据：{len(raw_hb.ch_names)} 个 Hb 通道")

# 5. 使用每条 annotation 自带的 onset、duration 建 block 设计矩阵
annotations = raw.annotations
if len(annotations) == 0:
    raise RuntimeError("数据中没有事件 annotations，无法建立任务设计矩阵。")

events = pd.DataFrame(
    {
        "trial_type": annotations.description,
        "onset": annotations.onset - raw.first_time,
        "duration": annotations.duration,
    }
)

# mne-nirs 的 make_first_level_design_matrix 接受一个统一的 stim_dur；
# 若每个 block 时长不同，直接把 annotation durations 交给 Nilearn
# 的同一底层 first-level 设计矩阵函数，避免把所有事件强行设成同一时长。
design_matrix = make_first_level_design_matrix(
    raw_hb.times,
    events,
    hrf_model="glover",
    drift_model="cosine",
    high_pass=0.01,
)
print("事件及其标注时长：")
print(events.to_string(index=False))
print(f"设计矩阵：{design_matrix.shape}，列={design_matrix.columns.tolist()}")

# 6. 对 HbO/HbR 长通道运行 GLM，并绘制设计矩阵与条件拓扑图
glm = run_glm(raw_hb, design_matrix)
conditions = events["trial_type"].unique().tolist()
plot_design_matrix(design_matrix)
glm.plot_topo(conditions=conditions)
plt.show()
```

## 各步输出说明

- 默认 SNIRF 样例读入 **40 个波长通道**，采样率约 **10.17 Hz**，共有 **128 个采样点**（约 **12.6 秒**）。
- 样例有 3 条标注，条件标签为 `1`、`2`、`6`，各自时长约为 **10.00、7.77、4.62 秒**。设计矩阵逐条使用这些标注时长，而不是套用同一个 `stim_dur`。
- 以 1 cm 为阈值，样例区分出 **16 个短通道波长通道**和 **24 个长通道波长通道**。短通道回归在光密度域执行；之后仅对长通道做 MBLL，`ppf=0.1`，得到 **24 个 Hb 通道**（HbO/HbR）。
- 样例设计矩阵为 **128 行 × 4 列**（3 个任务条件及常数项）。`run_glm` 返回 24 个通道的 GLM 结果；`plot_design_matrix` 绘制设计矩阵，`glm.plot_topo` 绘制所选条件的通道拓扑图。
- 此测试记录非常短，适合验证代码能否跑通，不代表有足够数据支持实际任务的可靠统计结论。

## 换成自己的 `.snirf` 听力/语言任务数据，只改哪几行

1. 将 `DATA_PATH` 改为自己的 `.snirf` 文件路径；保持 `DATA_FORMAT = "snirf"`。若从 NIRx 原始记录读取，改为 `DATA_FORMAT = "nirx"`，并把 `DATA_PATH` 指向包含 NIRx 配套文件的记录目录。
2. 若 annotations 已正确记录每个 block 的条件名、起始时间和持续时长，设计矩阵部分无需改动。若标注里还包括非任务事件，在创建 `events` 后按 `trial_type` 过滤，只保留任务条件。
3. 确认短通道确实存在且坐标正确。默认以 **1 cm** 源-探测器距离划分；如你的短通道定义不同，需一致地调整 `0.01` 阈值和设备几何配置。
4. 只有当任务条件需要对比特定条件时，才修改 `conditions` 或后续 GLM contrast；`conditions` 当前从 annotations 自动获取。

**NIRx 时长注意：** 仓库中的旧版 NIRx 示例适合验证 NIRx 读取和短通道回归，但标记本身不是可靠的 block 持续时长来源。若 NIRx reader 给出的标注时长不是实际任务时长，请在构建设计矩阵前将 `events["duration"]` 更新为实验记录中的真实 block 时长；不要把默认标注时长当成任务时长。

## 常见报错 + 解决

- **找不到 SNIRF/NIRx 文件**：从仓库根目录运行；SNIRF 的 `DATA_PATH` 指向 `.snirf` 文件，NIRx 的 `DATA_PATH` 指向包含 `.hdr`、`.wl1`、`.wl2` 等配套文件的目录。
- **`No short channels present` 或脚本报告没有长/短通道**：数据可能没有短通道，或探头坐标缺失/不正确，导致源-探测器距离不可用。确认 SNIRF/NIRx 中包含正确的探头几何与短通道配置；不要仅凭通道名称猜测距离。
- **`annotations` 为空**：数据文件没有包含任务标注。先在采集软件或预处理步骤中加入正确的事件标注，再运行 GLM。
- **设计矩阵没有预期的条件列**：检查 `events` 打印出的 `trial_type`、`onset` 和 `duration`；排除无关事件，确认标注名称对应听力/语言任务条件，时长为秒。
- **拓扑图报通道位置错误或没有图**：检查 `.snirf` 是否含有效 optode 坐标，并在可显示图形的环境运行。无图形界面时，可用 Matplotlib 非交互后端保存图像。
