# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在此代码库中工作时提供指导。

## 项目概述

CLIP（对比语言-图像预训练）是 OpenAI 的零样本图像分类神经网络。该模型通过在（图像，文本）对上使用对比学习进行训练，从自然语言监督中学习视觉概念。

## 开发命令

### 安装

```bash
# 安装依赖
pip install ftfy regex tqdm torch torchvision

# 以开发模式安装包
pip install -e .

# 安装开发依赖（包含 pytest）
pip install -e ".[dev]"
```

### 测试

```bash
# 运行所有测试
pytest

# 运行特定模型的测试
pytest tests/test_consistency.py::test_consistency[ViT-B/32]

# 简单导入测试
python simple_test.py
```

### 模型加载

```python
import clip

# 列出可用模型
models = clip.available_models()
# 返回: ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64',
#        'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']

# 加载模型（如需要会自动下载）
model, preprocess = clip.load("ViT-B/32", device="cuda")

# 从本地检查点加载
model, preprocess = clip.load("/path/to/checkpoint.pt", device="cuda")
```

## 架构

### 核心组件

**视觉编码器** (`clip/model.py`):
- `ModifiedResNet`: ResNet 变体（RN50, RN101, RN50x4, RN50x16, RN50x64），带注意力池化
- `VisionTransformer`: ViT 变体（ViT-B/32, ViT-B/16, ViT-L/14, ViT-L/14@336px）

**文本编码器** (`clip/model.py`):
- `Transformer`: 用于文本编码的因果自注意力 Transformer
- 使用 BPE 分词，词汇表大小为 49,152

**分词器** (`clip/simple_tokenizer.py`):
- `SimpleTokenizer`: 字节对编码（BPE）分词器
- 上下文长度：77 个 token（默认）
- 词汇表：`bpe_simple_vocab_16e6.txt.gz`

**主 CLIP 模型** (`clip/model.py`):
- 结合视觉和文本编码器
- 将两种模态投影到共享嵌入空间
- 使用学习的温度参数（`logit_scale`）进行对比学习
- 返回缩放 100 倍的余弦相似度 logits

### 模型流程

1. **图像处理**: 图像 → 预处理（调整大小/裁剪/归一化）→ 视觉编码器 → L2 归一化特征
2. **文本处理**: 文本 → BPE 分词器 → 文本编码器 → L2 归一化特征
3. **相似度**: 图像和文本特征之间的余弦相似度，由学习的温度参数缩放

### 关键文件

- `clip/clip.py`: 主 API（`available_models()`, `load()`, `tokenize()`）
- `clip/model.py`: 所有模型架构和 `build_model()` 工厂函数
- `clip/simple_tokenizer.py`: BPE 分词器实现
- `hubconf.py`: PyTorch Hub 集成
- `tests/test_consistency.py`: JIT 与非 JIT 一致性测试

## API 使用模式

### 基础推理

```python
import torch
import clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# 编码图像
image = preprocess(Image.open("image.jpg")).unsqueeze(0).to(device)
image_features = model.encode_image(image)

# 编码文本
text = clip.tokenize(["a dog", "a cat"]).to(device)
text_features = model.encode_text(text)

# 获取相似度分数
logits_per_image, logits_per_text = model(image, text)
probs = logits_per_image.softmax(dim=-1)
```

### 零样本分类

对于零样本分类，使用提示模板如 `"a photo of a {class}"` 可以提高性能。在计算相似度之前，特征应进行 L2 归一化。

### 线性探针评估

使用 `model.encode_image()` 提取特征，并在其上训练线性分类器（例如 LogisticRegression）。这对于评估表示质量很有用。

## 模型详情

### 可用模型

- **基于 ResNet**: RN50, RN101, RN50x4, RN50x16, RN50x64
- **基于 ViT**: ViT-B/32, ViT-B/16, ViT-L/14, ViT-L/14@336px

模型从 Azure CDN 下载，带 SHA256 验证。下载的模型默认缓存在 `~/.cache/clip/`。

### JIT vs 非 JIT

- JIT 模型：推理更快，TorchScript 编译
- 非 JIT 模型：更易于修改和调试
- 两者产生相同的结果（经测试验证）
- 使用 `jit=False` 参数加载非 JIT 版本

## 代码约定

### 模型架构

- 视觉和文本编码器输出 L2 归一化特征
- `logit_scale` 是一个学习参数（初始化为 ln(1/0.07)）
- 注意力在可用时使用 `float16` 以提高效率
- 模型支持 `encode_image()`、`encode_text()` 和组合的 `forward()` 方法

### 分词

- 最大上下文长度：77 个 token
- 文本被截断或填充到上下文长度
- 特殊 token：`<|startoftext|>` (49406), `<|endoftext|>` (49407)
- 所有文本输入使用 `clip.tokenize()`

### 测试

- 测试验证 JIT 和非 JIT 模型产生相同的输出
- 使用参数化测试检查所有可用模型
- 需要仓库根目录中的 `CLIP.png` 图像
- 容差：概率比较的 `atol=0.01, rtol=0.1`

## 重要注意事项

- 需要 PyTorch 1.7.1+（旧版本会发出警告）
- 模型期望使用特定变换预处理的 RGB 图像（由 `clip.load()` 返回）
- 图像预处理：调整大小到 224x224（或 ViT-L/14@336px 的 336x336），中心裁剪，使用 ImageNet 统计数据归一化
- 文本输入在传递给模型之前必须使用 `clip.tokenize()` 进行分词
- 所有特征在计算相似度之前都进行 L2 归一化
- 模型返回 logits（相似度 × 100），而不是原始余弦相似度
