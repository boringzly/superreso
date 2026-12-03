# 东营卫星影像 ×4 超分训练

这套代码使用 890 对 ×4 GeoTIFF。共享盘上的 ZIP 提供这些 GeoTIFF。K3s 离线镜像包含最新代码和预训练权重。每个样本从 0.8 米/像元的 4 波段卫星 LR 重建 0.2 米/像元的航片 RGB。沿用 711 对训练、89 对验证、90 对测试的空间划分。

K3s 部署见 [离线导入和启动说明](K3S.md)。

## 在 Ubuntu 上运行

把 ZIP 上传到 GPU 机器有余量的数据盘，解压后进入 `dongying_x4`。代码默认读取同目录下的 `data`。使用已有数据目录时，给各命令加 `--data-root /实际路径`，目录应包含 `manifest.csv`、`normalization.json` 和 `x4/`。

如果已有可识别两张 4090 的 PyTorch 2.9 环境，可以直接使用。以下命令在当前数据盘目录里建立隔离环境，使用 PyTorch 的 CUDA 12.8 wheel。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.9.1+cu128' \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple
python -m pip install -r requirements.txt
python fetch_pretrained.py
python train.py check
```

`check` 应当列出 2 张 CUDA 设备、NCCL 和三组样本计数。可用 `python train.py check --all` 逐个读取全部训练包影像。[PyTorch 安装文档](https://docs.pytorch.org/get-started/previous-versions/)

先跑一轮双卡冒烟测试，确认 NCCL、BF16、读取和保存都能工作。

```bash
bash train_2gpu.sh --epochs 1 --limit-train 16 --limit-val 4 --output runs/smoke
```

正式训练默认双卡、每卡 4 个样本、64×64 的 LR 随机裁块和 60 轮。4090 默认使用 BF16。单机使用 `torchrun` 启动，每卡对应一个进程。[torchrun 文档](https://docs.pytorch.org/docs/2.9/elastic/run.html)

```bash
bash train_2gpu.sh --output runs/dy_x4
```

显存不足时，可从新目录用 `--batch 2` 起一轮，正式训练期间保留同一配置。`last.pt` 保存模型、优化器和调度器，支持从最近完成的轮次继续。继续训练时沿用启动参数、设备数和数据集。

```bash
bash train_2gpu.sh --output runs/dy_x4 --resume runs/dy_x4/last.pt
```

## 验证、测试和出图

`metrics.csv` 记录每轮验证集 RGB PSNR、SSIM 和相同 LR 的双三次插值基线。`best.pt` 按验证 PSNR 选择。指标对每张图取平均，并裁去外侧 4 个 HR 像元。正式训练结束后用独立测试集评估一次。

```bash
python train.py eval --checkpoint runs/dy_x4/best.pt --split test
```

用训练包里任意一张四波段 LR 切片试推理。输出保留投影和地理范围，并写为 3 波段 RGB GeoTIFF。

```bash
LR_FILE="$(find data/x4/test/LR -maxdepth 1 -name '*.tif' -print -quit)"
python predict.py --checkpoint runs/dy_x4/best.pt \
  --input "$LR_FILE" --output runs/dy_x4/example_sr.tif
```

## 小样本模型

默认方法是 CVPRW 2026 的 FraIR 在东营四波段数据上的适配。使用公开的 SwinIR-S ×4 权重初始化，冻结主干。在注意力和前馈网络前加入论文的低秩重参数化形式，并学习卫星四波段到 RGB 的映射与颜色校正。默认可训练 14,667 个参数，约占模型参数的 1.55%。[FraIR 论文](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/papers/Korkmaz_FraIR_Fourier_Recomposition_Adapter_for_Image_Restoration_CVPRW_2026_paper.pdf) · [SwinIR 官方权重](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0)

输入按训练集的逐波段 P02/P98 归一化。训练使用 Charbonnier 像素损失和低权重梯度损失，并同步翻转、旋转 LR 与 HR。航空与卫星存在时相和色调差异，东营数据上的效果按独立测试集报告。

用于同一划分下的残差卷积对照时，可执行以下命令。

```bash
bash train_2gpu.sh --model residual --output runs/dy_x4_residual
```
