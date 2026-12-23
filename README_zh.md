# ONP 物体幻觉检测复现指南

[English](README.md) · [数据与标签](datasets/COCO/README.md) · [本机验证记录](docs/validation.md) · [原始输出与差值区间](results/metrics.csv)

本版只包含 **LLaVA-1.5-7B 和 COCO**。每张图的每类物体只评测首次提及。ONP（Object Name Probe）取原图描述中完整物体名称对应的第 16 层文本隐状态，求均值后用训练集拟合的 PCA 从 4,096 维降到 128 维，再标准化并输入 32 个隐藏单元的分类器。检测器没有接收无图差值、注意力、预测概率、生成位置或提及次数。

如果要判断结果差异来自哪里，建议依次固定分数、特征、描述，最后才重新生成描述。每次更换设备请保留独立的输出目录。许可情况和第三方材料见[来源说明](THIRD_PARTY_NOTICES.md)。

## 一、在另一台机器上先做哪一步

| 目的 | 需要的文件 | 需要 GPU 吗 |
|---|---|---|
| 核对 12 种方法的 60 个指标估计值和标准误 | 当前 Git 仓库或对应版本的 ONP-COCO.zip | 无需 |
| 固定特征，检查 ONP 推理或重新训练 | 再加 ONP-features.zip，约 176 MiB | CPU 可运行，原训练使用 CUDA |
| 固定特征，重做全部方法 | 再加 baselines-features.zip 和 VIB-Probe-features.zip | 建议一张 CUDA 卡 |
| 固定描述，重新提取 ONP 隐状态 | 源码包、LLaVA 权重和原始 COCO 图片 | 需要 |
| 从头生成描述并重建标签，复现全部方法 | 另需 COCO 标注、NLTK 资源、JAMES 专用环境和官方权重 | 需要 |

以下示例使用 Linux、Bash、Python 3.11。**通过 Git 克隆后，直接进入仓库根目录，从创建虚拟环境开始。** 三个可选特征包需单独传输。没有这些包也可以复算原表，或按第三、四节从图片和模型自行提取特征。

如果使用单独提供的源码包，将所选 ZIP 与 `SHA256SUMS` 放在同一个目录。只下载部分文件时，核对校验输出包含每个已下载文件。

```bash
sha256sum --check --ignore-missing SHA256SUMS
python3.11 -m zipfile -e ONP-COCO.zip .
cd Object-Hallucination-Detection
```

在仓库根目录运行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eval.txt
python -m reproducibility.check
bash scripts/run_all.sh scores
```

`scores` 直接读取存档预测分数。正常情况下最后输出 `Verified 60 metric estimates and bootstrap standard errors`。这一层能核对评测逻辑，不能验证模型预测本身。`outputs/full/` 下的 `scores.csv`、`per_seed.csv`、`metrics.csv`、`categories.csv` 和 `run.json` 分别保存逐条预测、分种子结果、汇总指标、逐类别结果和运行记录。

单独复现 [Object Category](methods/ObjectCategory/README.md) 时，在同一 CPU 环境运行以下命令即可。程序会根据训练集标注重新统计各类幻觉率，并将测试集得分与存档逐条比较，无需图像或特征包。

```bash
python -m experiments.main.run --mode fit --method ObjectCategory --device cpu \
    --output outputs/object_category
python -m reproducibility.compare scores --current outputs/object_category/scores.csv
```

## 二、固定特征，分开检查分类器推理与训练

按设备选择兼容的 PyTorch 2.8.0 和 torchvision 0.23.0 构建。原训练环境为 CUDA 12.8。以下命令假定特征 ZIP 在仓库的上一级目录，解压后会生成 `cache/`。程序会检查特征文件哈希、样本顺序和描述词元。

```bash
python -m pip install -r requirements.txt
bash scripts/check.sh
python -m zipfile -e ../ONP-features.zip .
DEVICE=cuda OUTPUT=outputs/frozen bash scripts/run_ours.sh predict
python -m reproducibility.compare scores --current outputs/frozen/scores.csv \
    --output outputs/frozen/difference.json
DEVICE=cuda OUTPUT=outputs/refit bash scripts/run_ours.sh fit
python -m reproducibility.compare scores --current outputs/refit/scores.csv \
    --output outputs/refit/difference.json
python -m reproducibility.compare metrics --current outputs/refit/metrics.csv
```

`predict` 固定原有 PCA、标准化参数和三个分类器。先看三个种子各自的最大绝对误差。若这一步吻合，`fit` 有偏差，再检查 PCA 和训练环境。只有 CPU 时将 `DEVICE=cuda` 换成 `DEVICE=cpu`。CPU 和 GPU 的 Dropout 随机序列可能不同。

若要重训全部探测器并重新计算其他方法的分数，在上述基础上执行以下命令。VIB-Probe 特征压缩后约 3.92 GiB，三个新分类器文件共约 1.51 GiB，需预留解压和训练空间。

```bash
python -m zipfile -e ../baselines-features.zip .
python -m zipfile -e ../VIB-Probe-features.zip .
DEVICE=cuda OUTPUT=outputs/all_fit bash scripts/run_all.sh fit
python -m reproducibility.compare scores --current outputs/all_fit/scores.csv
python -m reproducibility.compare metrics --current outputs/all_fit/metrics.csv
```

## 三、固定文本，检查另一台设备提取的隐状态

按 [COCO 数据说明](datasets/COCO/README.md) 准备 `val2014/` 图片和 [LLaVA 权重](https://huggingface.co/llava-hf/llava-1.5-7b-hf)。先核对图片和权重，再检查 6 张图。这里的回放指将原图和已经生成的词元送入模型，不重新采样文本。为防止覆盖原特征，新缓存放在 `cache/replay_onp`。

```bash
export VLM="$PWD/weights/llava-1.5-7b-hf"
export COCO="$PWD/data/COCO"
python -m reproducibility.check --model-path "$VLM" --data-root "$COCO" --device cuda
python -m reproducibility.smoke --model-path "$VLM" --data-root "$COCO"
DEVICE=cuda CACHE=cache/replay_onp bash scripts/run_ours.sh extract \
    --model-path "$VLM" --data-root "$COCO"
python -m reproducibility.compare features --reference cache --current cache/replay_onp --signal onp
DEVICE=cuda CACHE=cache/replay_onp OUTPUT=outputs/replay_head bash scripts/run_ours.sh predict
python -m reproducibility.compare scores --current outputs/replay_head/scores.csv \
    --output outputs/replay_head/difference.json
DEVICE=cuda CACHE=cache/replay_onp OUTPUT=outputs/replay_fit bash scripts/run_ours.sh fit
```

只做图片回放时可以跳过特征包，省去 `compare features` 这一步。比较时优先看同一条提及的隐状态余弦相似度和冻结分类器分数。两次运行的模型权重、推理库、注意力实现或图片预处理不同，都可能改变结果。

## 四、全部方法回放和从头生成

完整回放只需原图、模型和 JAMES 外部文件。按 [JAMES 指南](methods/JAMES/README.md) 单独安装其依赖并准备官方 J-List。普通方法使用 Transformers 4.57.1，JAMES 特征提取使用 5.9.0。脚本依次调用两个环境，并在普通环境中拟合分类器。

```bash
export JAMES_PYTHON="$PWD/.venv-james/bin/python"
export JLIST="$PWD/weights/JAMES-LLaVA-1.5-7b"
CACHE=cache/replay_all OUTPUT=outputs/replay_all bash scripts/run_all.sh replay
```

从头生成时，还需按 [COCO 数据说明](datasets/COCO/README.md) 准备 2014、2017 标注和 NLTK 数据。下列命令第一步用原描述重建标签，第二步重新生成、定位名称、构造标签、提取信号并评测。断点续跑会复用同一目录中已有的描述，换环境请换目录。

```bash
python -m datasets.COCO.prepare --model-path "$VLM" --data-root "$COCO" \
    --output outputs/rebuilt/mentions.csv --check-reference
CACHE=cache/fresh OUTPUT=outputs/fresh bash scripts/run_all.sh fresh
python -m reproducibility.compare captions --current outputs/fresh/captions.json.gz
```

如果文本变化，物体名称和样本数量也可能变化。先检查每张图第一个分歧词元，不能直接按行对齐比较分数。自生成的描述须和重建的 `mentions.csv`、`mentions.pair.json` 一起保留。

## 五、结果和评测范围

表中报告受试者工作特征曲线下面积（AUROC）和平均精确率（AP），均以百分比表示。± 后为固定训练种子、按测试图重抽得到的标准误。

| 方法 | AUROC | AP | 同位置 AUROC | 同类别 AUROC（每对等权） | 同类别 AUROC（每类等权） |
|---|---:|---:|---:|---:|---:|
| [Token Position](methods/TokenPosition/README.md) | 83.35 ± 0.47 | 55.97 ± 1.29 | 50.00 ± 0.00 | 80.85 ± 0.78 | 78.57 ± 1.06 |
| [Object Category](methods/ObjectCategory/README.md) | 74.29 ± 0.59 | 45.84 ± 1.11 | 62.19 ± 1.21 | 50.00 ± 0.00 | 50.00 ± 0.00 |
| [T-VHD](methods/T-VHD/README.md) | 75.37 ± 0.59 | 43.99 ± 1.14 | 54.48 ± 1.36 | 77.26 ± 0.89 | 75.79 ± 1.20 |
| [IC](methods/IC/README.md) | 75.37 ± 0.59 | 50.65 ± 1.19 | 68.84 ± 1.19 | 83.69 ± 0.86 | 82.17 ± 1.17 |
| [SVAR](methods/SVAR/README.md) | 80.59 ± 0.52 | 51.54 ± 1.23 | 54.15 ± 1.43 | 80.26 ± 0.79 | 78.93 ± 1.12 |
| [GLSim](methods/GLSim/README.md) | 83.05 ± 0.52 | 60.42 ± 1.32 | 62.18 ± 1.34 | 82.15 ± 0.86 | 80.51 ± 1.02 |
| [PAS](methods/PAS/README.md) | 83.85 ± 0.46 | 58.03 ± 1.28 | 55.18 ± 1.35 | 81.83 ± 0.75 | 79.14 ± 1.02 |
| [VisER](methods/VisER/README.md) | 85.63 ± 0.46 | 64.17 ± 1.25 | 69.84 ± 1.35 | 85.88 ± 0.66 | 85.05 ± 0.88 |
| [HaloProbe](methods/HaloProbe/README.md) | 90.95 ± 0.32 | 73.95 ± 1.03 | 83.41 ± 0.76 | 90.19 ± 0.51 | 87.88 ± 0.70 |
| [VIB-Probe](methods/VIB-Probe/README.md) | 92.18 ± 0.31 | 77.13 ± 0.99 | 85.87 ± 0.67 | 91.41 ± 0.51 | 89.79 ± 0.69 |
| [JAMES](methods/JAMES/README.md) | 92.99 ± 0.29 | 79.95 ± 0.97 | 87.58 ± 0.62 | 91.99 ± 0.48 | 90.06 ± 0.76 |
| [ONP](methods/ONP/README.md) | **93.46 ± 0.27** | **81.28 ± 0.92** | **88.30 ± 0.62** | **92.33 ± 0.46** | **91.92 ± 0.60** |

训练集有 2,500 张图、8,496 条提及，测试集有 2,498 张图、8,454 条提及，其中 2,175 条为幻觉。JAMES 官方 J-List 的 100 张图中有 7 张属于本项目训练集。原测试集与其重叠的 2299、3553 已对所有方法统一排除。

幻觉为正类，CSV 中的 `aupr` 对应表中的 AP。计算 AUROC 时，同分计 0.5。同位置和同类别两种限制分别使用。

- **同位置**（`matched`）只比较物体名称首词元在各自描述中位置完全相同的幻觉提及和真实提及。
- **同类别，每对等权**（`category`）只在同一 COCO 类别内比较幻觉提及和真实提及，不限制位置。共 453,217 对，每对权重相同。
- **同类别，每类等权**（`category_macro`）先计算各类的 AUROC，再取算术平均。80 类中有 74 类同时包含真实和幻觉提及，共 8,133 条，这些类别参与两种同类别指标的计算。例如，`person` 占所有同类别配对的 49.41%，在宏平均中只占 1/74。各类样本数和得分见 [categories.csv](results/categories.csv)。

Object Category 按训练集各类别的幻觉率打分，未见类别使用训练集总体幻觉率。同一类别内所有提及的分数相同，因此两项同类别 AUROC 均为 50%。

ONP、HaloProbe 和 VIB-Probe 使用 42、1042、2042 三个训练种子，分别计算各项指标后取均值。JAMES 在训练集内按图五折选择正则系数，拟合一次。[per_seed.csv](results/per_seed.csv) 保留各次独立训练的指标。

计算标准误时，按测试图配对重抽 2,000 次，12 张无提及的测试图也在抽样池中。每轮所有方法和种子共用同一批图，三种子方法先在该轮对每项指标取种子均值，再用 2,000 个结果计算标准差。[metrics.csv](results/metrics.csv) 中的 95% 置信区间取各轮配对差值（ONP 减去对应基线，单位为百分点）的第 2.5 和第 97.5 百分位数。

每轮宏平均只纳入该轮同时含有真实和幻觉提及的类别，平均 71.04 类，范围为 65–74 类。原始 74 类中有 6 类各只有 1 条幻觉提及，因此宏平均的标准误也反映了参与计算的类别变化。

ONP 的 PCA、标准化参数和分类器均仅用训练集拟合。开发期间，我们在本表所用的 COCO 测试集上比较了隐状态读取方式和分类器宽度，随后采用了 32 个隐藏单元。

## 目录

```text
methods/             ONP 和十一个基线各自的实现、设置及说明
datasets/COCO/       图像清单、划分、描述、名称边界、标注重建
models/              本地 LLaVA 加载和图像预处理
common/              生成、回放、词元对齐和缓存校验
experiments/main/    统一命令行入口
evaluation/          指标与按图配对重抽
reproducibility/     权重校验、样例检查和跨设备比较
results/             参考表、分种子结果、验证记录
scripts/             单方法与全方法命令
tests/               CPU 回归测试
```

各子目录的 `config.yaml` 使用 JSON 兼容语法，记录本次固定设置。部分字段仅作说明。主入口可执行参数以 `python -m experiments.main.run --help` 为准。
