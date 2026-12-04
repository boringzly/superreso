# 东营卫星影像 ×4 超分训练

从 0.8 米/像元的 4 波段卫星影像重建 0.2 米/像元的航片 RGB。数据集包含 890 对 GeoTIFF，按空间划分为 711 对训练、89 对验证、90 对测试。默认使用 FraIR 适配预训练的 SwinIR-S ×4。

## K3s 首次启动

**已有离线镜像就直接导入 K3s，无需先打镜像。** 配套离线训练包里的 `dongying_x4_cu128_amd64.tar` 已经包含训练代码、依赖和预训练权重。只有运行代码或依赖发生变化，或者手头没有镜像归档时，才走[镜像重建流程](K3S.md#重建镜像)。

### 1. 把四个文件放到 GPU 节点的数据盘

| 文件 | 用途 |
| --- | --- |
| `dongying_x4_cu128_amd64.tar` | 已打包的 Linux amd64 镜像，约 4.51 GB |
| `dongying_x4_cu128_amd64.tar.sha256` | 镜像校验文件 |
| `dongying_x4_training.zip` | 提取其中的 `dongying_x4/data/` 作为训练数据 |
| `k3s_train.sh` | 在指定 GPU 节点创建双卡训练 Job |

在 GPU 节点导入镜像并准备数据，在 K3s 控制面或已配置有效 kubeconfig 的机器查询节点和提交 Job。GPU 节点需要在 K3s 中暴露至少 2 个 `nvidia.com/gpu`。建议给 K3s 的 containerd 存储留约 15 GB 可用空间。镜像自带 CUDA 12.8 运行库，支持 CUDA 13.2 的宿主驱动可以使用，宿主机无需安装 `nvcc`。 [K3s GPU 运行时](https://docs.k3s.io/advanced#nvidia-container-runtime) · [NVIDIA CUDA 兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

### 2. 在 GPU 节点导入镜像并解压数据

在离线训练包所在目录执行。

```bash
sha256sum -c dongying_x4_cu128_amd64.tar.sha256
k3s ctr -n k8s.io images import dongying_x4_cu128_amd64.tar
k3s ctr -n k8s.io images ls | grep -F 'docker.io/library/dongying-superreso:x4-cu128'

unzip -n dongying_x4_training.zip 'dongying_x4/data/*'
DATA_ROOT="$PWD/dongying_x4/data"
RUN_ROOT="$PWD/dongying-runs"
mkdir -p "$RUN_ROOT"
printf 'DATA_ROOT=%s\nRUN_ROOT=%s\n' "$DATA_ROOT" "$RUN_ROOT"
```

记下两个绝对路径。镜像、数据和结果目录应位于同一 GPU 节点。镜像已在该节点导入且标签可查时，可以跳过重复导入。 [K3s 镜像导入](https://docs.k3s.io/add-ons/import-images)

### 3. 通过控制面提交双卡检查

在 K3s 控制面或已配置有效 kubeconfig 的机器执行以下命令。如果 GPU 节点上的 `kubectl` 连接 `localhost:8080` 失败，先切换到能访问集群 API 的机器。 [K3s 集群访问](https://docs.k3s.io/cluster-access)

```bash
k3s kubectl get nodes -o 'custom-columns=NODE:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
```

在 `k3s_train.sh` 所在目录执行以下命令。将 `GPU_NODE` 换成上面查到的节点名，`DATA_ROOT` 和 `RUN_ROOT` 填第 2 步记下的 **GPU 节点绝对路径**。如果在不同机器提交 Job，依然使用 GPU 节点上的路径。检查任务使用 16 对训练样本和 4 对验证样本。

```bash
GPU_NODE='实际的 GPU 节点名'
DATA_ROOT='/GPU节点上的绝对路径/dongying_x4/data'
RUN_ROOT='/GPU节点上的绝对路径/dongying-runs'
SR_JOB_NAME=dongying-x4-smoke bash k3s_train.sh "$GPU_NODE" "$DATA_ROOT" "$RUN_ROOT" \
  --epochs 1 --limit-train 16 --limit-val 4 --output /runs/smoke
k3s kubectl logs -f job/dongying-x4-smoke
k3s kubectl get job dongying-x4-smoke
```

### 4. 检查任务完成后启动正式训练

```bash
SR_JOB_NAME=dongying-x4-train bash k3s_train.sh "$GPU_NODE" "$DATA_ROOT" "$RUN_ROOT"
k3s kubectl logs -f job/dongying-x4-train
```

正式训练默认双卡 BF16、每卡批大小 4、LR 裁块 64×64、60 轮。训练结果保存在 `dongying-runs/dy_x4/`，包括 `best.pt`、`last.pt` 和 `metrics.csv`。续训、RuntimeClass 和镜像重建见 [K3s 详细说明](K3S.md)。

## 直接用 Python 运行

使用该方式时，在源码仓库目录执行。`DATA_ROOT` 指向包含 `manifest.csv`、`normalization.json` 和 `x4/` 的目录。已有能识别两张 4090 的 PyTorch 2.9 环境时，可以跳过虚拟环境和 PyTorch 安装。

```bash
DATA_ROOT='/实际路径/dongying_x4/data'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.9.1+cu128' \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple
python -m pip install -r requirements.txt
python fetch_pretrained.py
python train.py check --data-root "$DATA_ROOT"
```

`check` 会列出 CUDA 设备、NCCL 和三组样本计数。附加 `--all` 可逐个读取全部样本。训练由 `torchrun` 在单机双卡上启动。 [PyTorch 安装文档](https://docs.pytorch.org/get-started/previous-versions/) · [torchrun 文档](https://docs.pytorch.org/docs/2.9/elastic/run.html)

```bash
bash train_2gpu.sh --data-root "$DATA_ROOT" --epochs 1 --limit-train 16 --limit-val 4 --output runs/smoke
bash train_2gpu.sh --data-root "$DATA_ROOT" --output runs/dy_x4
```

`last.pt` 保存模型、优化器和调度器。用 `--resume runs/dy_x4/last.pt --output runs/dy_x4` 从已完成的轮次继续，并沿用原启动设置和数据路径。

## 验证、测试和出图

`metrics.csv` 记录每轮验证集 RGB PSNR、SSIM 和同一 LR 的双三次插值基线。`best.pt` 按验证 PSNR 选择。指标对每张图取平均，并裁去外侧 4 个 HR 像元。训练结束后可在有相同环境的机器上评估独立测试集。

```bash
python train.py eval --data-root "$DATA_ROOT" --checkpoint runs/dy_x4/best.pt --split test

LR_FILE="$(find "$DATA_ROOT/x4/test/LR" -maxdepth 1 -name '*.tif' -print -quit)"
python predict.py --checkpoint runs/dy_x4/best.pt \
  --input "$LR_FILE" --output runs/dy_x4/example_sr.tif
```

推理输出为保留投影和地理范围的 3 波段 RGB GeoTIFF。若权重来自 K3s，填写实际的权重路径，例如 `dongying-runs/dy_x4/best.pt`。

### 周期网格校正

原 FraIR 第 46 轮权重可配合 `predict.py --degrid` 使用。推理时从每张输出的平坦区域估计 4×4 周期亮度与色彩偏差，在低对比度区域减去零均值校正，并保护高对比度轮廓和无效像元附近区域。校正使用原权重，输出仍为带投影、地理范围和有效像元掩膜的 RGB GeoTIFF。 [上采样周期性伪影研究](https://distill.pub/2016/deconv-checkerboard/)

```bash
BASELINE='/实际路径/dongying-runs/dy_x4_rerun_20261204_014359/best.pt'
python predict.py --checkpoint "$BASELINE" --input "$LR_FILE" \
  --output runs/example_sr_degrid.tif --device cpu --degrid
```

校正参数在 89 对验证样本上确定。90 对独立测试样本的平均 4 像元周期亮度残差从 0.836 降到 0.308 灰度级，RGB PSNR 从 17.613 升到 17.619 dB，SSIM 从 0.4574 升到 0.4636，强边缘 F1 从 0.1015 变为 0.1006。周期残差的统计方法是从亮度减去 5×5 局部均值，按输出像元在 4×4 周期内的位置分别取均值，再计算这些均值的标准差。

## 清晰度对照

同一份数据上，先用已完成的 64×64 LR 裁块、梯度损失权重 0.05 的 FraIR 作为基线。对照组用 96×96 的 LR 裁块（对应 384×384 HR），将梯度损失权重调到 0.20，每卡批大小保持 4。保留每 15 轮的权重，便于按验证集的边缘表现挑选结果。

继续用原离线镜像。在 K3s 控制面沿用第 3 步设置的变量，给对照组单独的 Job 名称与输出目录。

```bash
SR_JOB_NAME=dongying-x4-detail bash k3s_train.sh "$GPU_NODE" "$DATA_ROOT" "$RUN_ROOT" \
  --epochs 60 --batch 4 --crop 96 --edge-weight 0.20 --save-every 15 --output /runs/dy_x4_detail
k3s kubectl logs -f job/dongying-x4-detail
```

训练结束后，在有 PyTorch 和本仓库 Python 依赖的机器上执行。把 `BASELINE` 设为上一轮的权重路径，`DETAIL` 设为本轮结果目录。

```bash
BASELINE='/实际路径/dongying-runs/dy_x4/best.pt'
DETAIL='/实际路径/dongying-runs/dy_x4_detail'
python compare_detail.py --data-root "$DATA_ROOT" --split val \
  "$BASELINE" "$DETAIL/best.pt" "$DETAIL"/epoch_*.pt
```

对照脚本报告 PSNR、SSIM 和边缘精确率、召回率及 F1，同时给出原始双三次与基于训练集线性校色的双三次分数。边缘使用航片亮度梯度的第 90 百分位作阈值（最低为 2/255），匹配容许各方向相差 2 个 HR 像元。挑选权重时结合 F1、精确率和同位置的道路、建筑、岸线局部图。确定权重后再用 `--split test` 评估。

## 局部对齐后的细节微调

上一组大裁块和全图梯度损失对照的独立测试 PSNR 基本持平，强边缘 F1 从 0.1015 降至 0.0926。这组从原 FraIR 第 46 轮 `best.pt` 初始化，使用 64×64 LR 裁块、每卡批大小 4，重新初始化优化器，以较低学习率微调 24 轮。

像素损失使用全部训练对。额外的亮度梯度匹配只在卫星和下采样航片局部相关峰可靠且估计偏移不超过 0.55 个 LR 像元的区域使用，并给航片强边缘更大权重。当前掩膜覆盖 540/711 个训练切片的 1,046 个区域。训练、验证和测试沿用原始划分。 [真实影像超分配准研究](https://openaccess.thecvf.com/content/ACCV2024/papers/Elezabi_Enhanced_Super-Resolution_Training_via_Mimicked_Alignment_for_Real-World_Scenes_ACCV_2024_paper.pdf) · [超分梯度监督研究](https://openaccess.thecvf.com/content_CVPR_2020/papers/Ma_Structure-Preserving_Super_Resolution_With_Gradient_Guidance_CVPR_2020_paper.pdf)

把含 `edge_regions.json` 的训练源码目录放到 GPU 节点，记为 `SOURCE_ROOT`。旧镜像继续提供 PyTorch 和 CUDA 环境。通过更新的 `k3s_train.sh` 将源码目录只读挂载到容器，在 K3s 控制面提交。

```bash
SOURCE_ROOT='/GPU节点上的绝对路径/dongying_x4_aligned'
SR_SOURCE_DIR="$SOURCE_ROOT" SR_JOB_NAME=dongying-x4-aligned bash k3s_train.sh \
  "$GPU_NODE" "$DATA_ROOT" "$RUN_ROOT" \
  --init-weights /runs/dy_x4_rerun_20261204_014359/best.pt \
  --edge-regions /training-source/edge_regions.json \
  --epochs 24 --batch 4 --crop 64 --lr 0.00008 --min-lr 0.000004 \
  --edge-weight 0.15 --save-every 6 --output /runs/dy_x4_aligned
```

日志先打印原权重的验证结果，再打印各轮的强边缘 F1 和召回。训练结果中 `best_edge.pt` 按验证集 F1 选择，`best.pt` 按验证集 PSNR 选择。用上面的对照脚本比较这两个权重与原权重，结合边缘精确率和同位置局部图定版，最后在固定测试集上复核。中断后用同样设置将 `--init-weights` 换成 `--resume /runs/dy_x4_aligned/last.pt`。

若要重生成掩膜，在安装了 OpenCV 的训练 Python 环境执行 `python prepare_edge_regions.py --data-root "$DATA_ROOT" --output edge_regions.json`。生产训练时直接使用已生成的掩膜。

### 重配准数据的训练对照

新版保留 711 对训练样本，重新采样了其中通过局部校核的 96 对，并按相同规则生成新版边缘掩膜。训练沿用原局部对齐微调的 FraIR 参数组、裁块、批大小、学习率和 24 轮调度。验证和测试使用原有的影像文件，便于比较数据改动带来的效果。

用新版 `data/` 作 `DATA_ROOT`，将新版 `source/` 挂载到容器。通过 `--init-original-weights` 从原数据第 46 轮权重初始化。训练器以 `registration_summary.json` 校验两版数据签名，并为本轮创建新的优化器和学习率调度器。

```bash
SR_SOURCE_DIR="$SOURCE_ROOT" SR_JOB_NAME=dongying-x4-registered bash k3s_train.sh \
  "$GPU_NODE" "$DATA_ROOT" "$RUN_ROOT" \
  --init-original-weights /runs/dy_x4_rerun_20261204_014359/best.pt \
  --edge-regions /data/edge_regions.json \
  --epochs 24 --batch 4 --crop 64 --lr 0.00008 --min-lr 0.000004 \
  --edge-weight 0.15 --save-every 6 --output /runs/dy_x4_registered
```

用各自数据目录评估旧版与新版权重，按验证集强边缘 F1 选新版候选，再在同一批独立测试影像上复核边缘召回、边缘精确率和道路及房屋的同位置图。续训使用本轮 `last.pt` 和本轮的数据目录、掩膜及参数，将初始化选项换成 `--resume /runs/dy_x4_registered/last.pt`。

### 单独微调 ×4 重建头

局部对齐微调在同一批独立测试样本上得到 0.1006 的强边缘 F1，原 FraIR 权重为 0.1015。接下来沿用局部对齐组的初始化、数据、裁块、损失与学习率，切换为 `--train-head-only`。这组只更新 SwinIR 的 ×4 重建卷积（25,968 个参数），冻结 FraIR 适配器、光谱映射和颜色校正。

用 `dongying_x4_head` 源码目录作为 GPU 节点上的 `SOURCE_ROOT`，沿用挂载源码的脚本和原离线镜像。

```bash
SOURCE_ROOT='/GPU节点上的绝对路径/dongying_x4_head'
SR_SOURCE_DIR="$SOURCE_ROOT" SR_JOB_NAME=dongying-x4-head bash k3s_train.sh \
  "$GPU_NODE" "$DATA_ROOT" "$RUN_ROOT" \
  --train-head-only --init-weights /runs/dy_x4_rerun_20261204_014359/best.pt \
  --edge-regions /training-source/edge_regions.json \
  --epochs 24 --batch 4 --crop 64 --lr 0.00008 --min-lr 0.000004 \
  --edge-weight 0.15 --save-every 6 --output /runs/dy_x4_head
```

启动日志应显示 `train_scope=reconstruction_head` 和 `trainable=25,968/944,295`。按固定验证集选择 `best_edge.pt`，后用独立测试集和同位置放大图对比原 FraIR 及局部对齐微调。续训使用原参数并将 `--init-weights` 换成 `--resume /runs/dy_x4_head/last.pt`。

## 小样本模型

默认方法是 CVPRW 2026 的 FraIR 在东营四波段数据上的适配。使用公开的 SwinIR-S ×4 权重初始化，冻结主干。在注意力和前馈网络前加入论文的低秩重参数化形式，并学习卫星四波段到 RGB 的映射与颜色校正。默认可训练 14,667 个参数，约占模型参数的 1.55%。 [FraIR 论文](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/papers/Korkmaz_FraIR_Fourier_Recomposition_Adapter_for_Image_Restoration_CVPRW_2026_paper.pdf) · [SwinIR 官方权重](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0)

输入按训练集逐波段 P02/P98 归一化。训练使用 Charbonnier 像素损失和低权重梯度损失，并同步翻转、旋转 LR 与 HR。航空与卫星存在时相和色调差异，东营数据上的效果按独立测试集报告。训练残差卷积对照时，附加 `--model residual` 并指定单独的结果目录。
