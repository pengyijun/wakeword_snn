# 基于脉冲神经网络（SNN）的关键词检测 / 唤醒词识别

采用 1 秒、16 kHz 语音作为输入，提取 40 维 MFCC（98×40 时频特征），通过
Direct Coding 将连续的 MFCC 特征直接送入 SNN，并在 10 个时间步内进行脉冲
神经元状态更新，实现 8 个关键词 + 1 个背景噪声（silence）共 **9 类**的
多分类检测。

- **关键词**：`down` `go` `no` `off` `on` `stop` `up` `yes`
- **参考精度**：验证集约 91.1%，测试集约 90.8%

---

## 网络结构

两层的卷积脉冲神经网络（SpikeCNN）：

| 层 | 结构 |
|---|---|
| Conv1 | 64 个滤波器，卷积核 20×8，3×3 / stride 3 池化 |
| Conv2 | 32 个滤波器，卷积核 10×4，无池化 |
| FC1 | 100 单元全连接层 |
| FC out | 9 类输出层 |

在三个位置使用 IF 神经元，采用阈值减法方式软复位；使用 SpikingJelly 的
IF 神经元与多步 SNN，通过 ATan 代理梯度（surrogate gradient）和 BPTT 训练。

---

## 文件说明

```
download_dataset.py    数据下载脚本（自动下载并解压 Speech Commands v0.01）
train.py               训练入口：配置、音频预处理、数据集、训练/评估循环
model.py               SpikeCNN 模型定义
layers.py              脉冲构建块（IF 神经元、ConvSpikeBlock）
infer.py               推理脚本（对 wav 做滑动窗口分类）
best_spikecnn.pth      训练好的模型权重
data_speech_commands_v0.01/   数据集目录
```

---

## 环境要求

需要 conda 环境 `spikingjelly`，依赖如下：

- python（3.10）
- torch
- spikingjelly
- librosa
- numpy

首次搭建环境示例：

```bash
conda create -n spikingjelly python=3.10
conda activate spikingjelly
pip install torch spikingjelly librosa numpy
```

---

## 数据准备

无需手动下载，直接运行下载脚本：

```bash
python download_dataset.py
```

脚本会：

1. 从官方地址下载 `speech_commands_v0.01.tar.gz`（约 1.5 GB，带进度显示）；
2. 解压并只保留 `train.py` 需要的文件夹——**8 个关键词 + `_background_noise_`**；
3. 生成如下目录结构：

```
data_speech_commands_v0.01/
    down/  go/  no/  off/  on/  stop/  up/  yes/
    _background_noise/
```

> **注意**：`train.py` 会自动按排序后的关键词文件夹生成类别标签（0..N-1），
> 并额外从 `_background_noise_` 采样生成 `silence` 类。因此**下载的文件夹
> 数量 = 关键词类别数**。如果想换关键词，改 `download_dataset.py` 顶部的
> `KEYWORDS` 列表即可。

`infer.py` 会从 `train.py` 导入类别名，因此即使只做推理，也必须保留
`data_speech_commands_v0.01` 目录，否则会报 `FileNotFoundError`。

---

## 训练

在 `spikingjelly` 环境里执行：

```bash
python train.py
```

训练过程会：

1. 扫描 `data_speech_commands_v0.01` 下的关键词文件夹，生成类别标签；
2. 将所有样本（约 2 万个 1 秒片段）的 MFCC 预计算到内存缓存；
3. 按 8:1:1 划分 train/val/test，训练时对关键词样本做时间平移和背景噪声
   混合（SNR 5~20 dB）两种数据增强；
4. 每个 epoch 在验证集上评估，验证准确率最高时保存 `best_spikecnn.pth`。

训练参数（可在 `train.py` 顶部修改）：

| 参数 | 默认值 |
|---|---|
| `BATCH_SIZE` | 16 |
| `EPOCHS` | 30 |
| `LEARNING_RATE` | 1e-3 |
| `T`（时间步） | 10 |
| `MAX_SHIFT`（时间平移帧数） | 40 |
| `MIX_PROB`（噪声混合概率） | 0.8 |
| `SNR_RANGE` | (5.0, 20.0) |
| `N_SILENCE`（silence 样本数） | 2300 |

> 预计算 MFCC 会占用较多内存（约 2 万样本 × 98×40 float32，约 300 MB 以上），
> 请确保内存充足。

---

## 推理

训练完成后（或直接使用已提供的 `best_spikecnn.pth`），执行：

```bash
python infer.py 音频路径 [--checkpoint 模型路径] [--hop 步长]
```

示例：

```bash
# 用数据集里的样本验证（应预测为对应词）
python infer.py data_speech_commands_v0.01/yes/004ae714_nohash_0.wav

# 对任意音频推理
python infer.py my_audio.wav --checkpoint best_spikecnn.pth --hop 0.1
```

参数说明：

- `audio`：待识别的 `.wav` 文件路径（任意长度，自动重采样到 16 kHz）；
- `--checkpoint`：模型权重路径，默认 `best_spikecnn.pth`；
- `--hop`：滑动窗口步长（秒），默认 0.1。

脚本会用 1 秒窗口在整段音频上滑动，逐窗口分类，输出最优匹配结果：预测
类别、置信度、触发窗口起点时间，以及 Top-3 概率。

---

## 常见问题

- **`down` 被判成 `on`、`on` 被判成 `off` 等**：这些词音素本身相近
  （`down`/`on` 都带 /n/ 鼻音尾，`on`/`off` 只差结尾 /n/ vs /f/），是 MFCC
  特征下天然难区分的词对。用**自己的录音**（mp3、偏轻、不同麦克风）会进一步
  加重误判，因为模型只在 Google 母语者、16 kHz wav、接近满幅的干净数据上训练过。

- **自录测试音频的建议**：录成 16 kHz wav、响度足够（峰值 0.5~0.9）、贴近
  麦克风、减少背景噪声，识别效果会明显更好。

- **唤醒词场景**：`infer.py` 目前是对整段音频所有窗口取全局 argmax，会挑出
  置信度最高的那个窗口。真实唤醒词应用建议加置信度阈值，并只对检测到语音的
  窗口进行判断。
