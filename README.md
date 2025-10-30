# Transformer: 英法翻译（PyTorch 实现）

![Transformer_model](https://raw.githubusercontent.com/Flower-Melon/image/main/img/2025/Transformer_model.png)

一个从零实现的 Transformer 序列到序列（Seq2Seq）模型，用于英语到法语的轻量级机器翻译任务。项目代码主要参考并改写自《动手学深度学习（PyTorch 版）》，旨在学习 Transformer 的关键组件与训练/推理流程。

## 特性概览

- 纯 PyTorch 实现的 Encoder-Decoder Transformer
- 多头注意力、位置编码、基于位置的前馈网络、残差与层归一化等模块齐全
- 端到端训练/推理脚本：`train.py`、`demo.py`、`evaluate.py`
- 自动下载并预处理 D2L 英法平行语料（fra-eng）
- BLEU 指标评估与简单推理示例
- GPU/CPU 自适应（自动检测 CUDA）

## 仓库结构

```
config.py              # 统一的模型与训练超参数
train.py               # 训练脚本（保存 checkpoint）
demo.py                # 小样例推理与 BLEU 展示
evaluate.py            # 遍历数据集计算平均 BLEU
requirements.txt       # 依赖版本
data/                  # 数据下载与预处理
	Dowload.py           # 自动下载/解压 D2L fra-eng 数据集
	fra-eng/             # 解压后的数据将放在此目录（自动生成）
model/                 # 模型实现
	layers/              # 基础层（注意力、位置编码、FFN、AddNorm）
	blocks/              # 编码器/解码器块
	models/              # Encoder/Decoder/Transformer 组网
utils/                 # 工具函数
	DataLoader.py        # 语料预处理、词表、DataLoader 构建
	MaskedSoftmaxCELoss.py # 掩蔽交叉熵
	GradClipping.py      # 梯度裁剪
	bleu.py              # BLEU 计算
saved_models/          # 训练所得权重（示例 200/500 epoch）
```

## 环境要求

- Python 3.8+
- PyTorch 1.12（见 `requirements.txt`）

安装依赖（Windows PowerShell / Linux / macOS 均可）：

```powershell
pip install -r requirements.txt
```

提示：若需使用 GPU，请确保正确安装匹配 CUDA 版本的 PyTorch。

## 数据集

项目会自动下载《动手学深度学习》提供的英法平行语料 fra-eng（约 135k 行），下载与读取逻辑见 `data/Dowload.py` 与 `utils/DataLoader.py`。

默认仅使用前 600 行样本来构建词表并训练/评估（便于快速实验）：

- `utils/DataLoader.load_data_nmt(..., num_examples=600)` 中的 `num_examples` 默认为 600。
- 若想训练更大数据量，可在调用处或函数内部调整该参数。

## 快速上手

### 1) 训练

`train.py` 会根据 `config.py` 的超参数启动训练，并将权重保存到 `saved_models/transformer_ep_{num_epochs}.pth`：

```powershell
python train.py
```

默认配置（`config.py`）下：

- 训练轮次：`num_epochs = 500`（因此默认保存为 `saved_models/transformer_ep_500.pth`）
- 批大小：`batch_size = 64`
- 序列长度：`num_steps = 10`
- 学习率：`lr = 0.005`
- 模型维度：`num_hiddens = 32`，`num_layers = 2`，`num_heads = 4`，`ffn_num_hiddens = 64`

训练过程中会输出损失并绘制 Loss 曲线（使用 `matplotlib`）。训练结束自动保存权重到 `config.save_path`。

### 2) 推理 Demo

`demo.py` 会加载 `config.save_path` 对若干句子进行翻译并计算 BLEU：

```powershell
python demo.py
```

示例（输入→预测，附 BLEU）：

- `go .` → `va !`，BLEU≈0.x
- `i'm home .` → `je suis chez moi .`，BLEU≈0.x

实际输出取决于训练轮次与随机性，仅作学习参考。

### 3) 评估（平均 BLEU）

`evaluate.py` 将遍历 DataLoader （默认 600 样本，batch=1），逐句预测并计算平均 BLEU：

```powershell
python evaluate.py
```

脚本在加载 checkpoint 前包含一次“词表大小兼容性检查”，若不匹配会给出修复建议（保持和训练阶段一致的 `num_examples`/vocab）。

## 参考

- 《动手学深度学习（PyTorch 版）》
- Vaswani et al., “Attention Is All You Need”, NeurIPS 2017

---

## 写在最后

> 一年前，我头一次从电话那头，大洋的彼岸，留学的瓜那里听到了 `Transformer` 这个名词，她说在面试里被问到时轻松默写了 `Transformer`。
> 彼时的我对深度学习一窍不通（当然现在也就算是了解了皮毛），还在为如何通过模式识别课程设计而抓耳挠腮，而当时的瓜已经可以凭借过硬的专业能力找到月薪一万的实习工作了。

> 一年后的今天，我和花早已经渐行渐远，经历了这么长时间我以为已经不在乎了，但是和花之间过去六年的回忆总能在夜深人静时悄悄拆封我的伤口。
> 如今的花正奔向更好的未来，为追求自己的梦想而努力；而我早已失去了热情和动力，生活像不可抗拒的洪流，我不过是被卷携其中而向前。

> 现在我也能默写 `Transformer` 了，或许也是时候永远放下了吧。