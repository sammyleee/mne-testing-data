# EEG：读取、分段与 ERP 平均

这个文档干嘛用的：用仓库中的 EEGLAB 连续 EEG 文件演示从读取数据、提取事件、分段和基线校正，到计算平均 ERP 并绘图的完整流程。代码默认从仓库根目录运行。

## 运行代码

先安装依赖：

```bash
python -m pip install mne
```

将以下代码保存为 Python 脚本，或在仓库根目录的 Notebook 中逐段运行：

```python
import mne

# 换成自己的 EEGLAB .set 文件时，改这一行。
# 若数据另存为 .fdt，配套 .fdt 必须与 .set 位于同一目录。
EEG_FILE = "EEGLAB/test_raw.set"

# 1. 读取连续 EEG
raw = mne.io.read_raw_eeglab(EEG_FILE, preload=True)
print(
    f"读取完成：{len(raw.ch_names)} 通道，"
    f"{raw.info['sfreq']:g} Hz，{raw.n_times} 个采样点，"
    f"{raw.n_times / raw.info['sfreq']:.2f} 秒"
)

# 2. 从 EEGLAB annotations 创建 MNE events
events, event_id = mne.events_from_annotations(raw)
print("事件映射：", event_id)
print("事件总数：", len(events))

# 3. 选择要分析的事件并分段，同时对 -0.2 到 0 秒做基线校正
# 换自己的数据时，若事件标注不是 square，请修改这里的事件名称。
condition = "square"
epochs = mne.Epochs(
    raw,
    events,
    event_id={condition: event_id[condition]},
    tmin=-0.2,
    tmax=0.8,
    baseline=(None, 0),
    preload=True,
)
print(f"{condition}：{len(epochs)} epochs，{len(epochs.ch_names)} 通道")

# 4. 对选中的 epochs 求平均，并绘制 ERP
evoked = epochs.average()
evoked.plot(spatial_colors=True)
mne.viz.show()
```

## 各步输出说明

- 读取 `EEGLAB/test_raw.set` 后为 **32 通道、128 Hz、30,504 个采样点**，记录时长约 **238.3 秒**。
- 文件包含 154 个 `rt` 和 `square` 标注事件；代码选择 `square`，得到 **80 epochs**。
- 每个 epoch 从事件前 0.2 秒到事件后 0.8 秒，基线区间为事件前到事件时刻（`-0.2` 至 `0` 秒）。
- `epochs.average()` 对这 80 段逐通道求平均，结果是 MNE 的 `Evoked` 对象；`evoked.plot()` 绘制波形。

## 换成自己的 64 通道数据，只改哪几行

1. 将 `EEG_FILE` 改为自己的 `.set` 相对路径，例如 `data/my_subject.set`。如果 `.set` 引用外部 `.fdt`，需一并放好配套文件。
2. 将 `condition = "square"` 改成 `event_id` 打印出的目标事件名；可用 `print(event_id)` 查看可用标注。若事件名不是字符串映射中的名称，按自己的事件映射调整 `event_id={...}`。
3. 按实验时序调整 `tmin`、`tmax` 和 `baseline`。64 通道无需改其他代码；通道数会从文件元数据自动读取。

例如，目标事件叫 `Language`、分析窗为 -0.2 到 1 秒时，改为：

```python
condition = "Language"
# Epochs 参数中：
# tmin=-0.2, tmax=1.0, baseline=(-0.2, 0)
```

## 常见报错 + 解决

- **找不到 `.fdt` 或读取数据失败**：确认 `.set` 引用的 `.fdt` 文件存在、文件名和大小写正确，并与 `.set` 放在同一目录。单文件 `.set` 不需要 `.fdt`。
- **`KeyError: 'square'`**：数据没有 `square` 事件。先查看 `event_id`，将 `condition` 换为实际事件名；确认文件含 annotations。
- **没有 epochs / epochs 被丢弃**：确认所选事件确实存在，且 `tmin`/`tmax` 没有超出数据边界。检查 `len(epochs)` 和 MNE 的边界警告。
- **基线区间错误**：基线时间必须落在 epoch 时间窗内；例如 `baseline=(-0.2, 0)` 要求 `tmin <= -0.2` 且 `tmax >= 0`。
- **没有图形窗口**：在无桌面环境中可在 Notebook 使用 `%matplotlib inline`；服务器上可将 `evoked.plot(show=False)` 返回的图保存为图片。
