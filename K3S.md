# K3s 双卡训练

镜像标签为 `docker.io/library/dongying-superreso:x4-cu128`，适用于 `linux/amd64`。镜像内含 PyTorch 2.9.1、CUDA 12.8 运行库、cuDNN 9、NCCL、Rasterio、FraIR 训练代码和预训练权重。`nvidia-smi` 显示 CUDA 13.2 表示宿主驱动支持的 CUDA 版本。该驱动能运行 CUDA 12.8 二进制，宿主机缺少 `nvcc` 不影响这里的训练。[NVIDIA CUDA 兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [PyTorch 基础镜像](https://hub.docker.com/layers/pytorch/pytorch/2.9.1-cuda12.8-cudnn9-runtime/images/sha256-7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385)

已有离线镜像时，直接按下面的步骤导入 GPU 节点。`Dockerfile` 用于从源码重建镜像。

## 导入 GPU 节点

把镜像 `dongying_x4_cu128_amd64.tar`、训练数据包 `dongying_x4_training.zip`、`dongying_x4_cu128_amd64.tar.sha256` 和 `k3s_train.sh` 放到 GPU 节点有余量的数据盘。镜像导入会在 K3s 的 containerd 存储中保留压缩内容和解包层，请先确认该存储所在磁盘有足够空间。

以下命令在 GPU 节点执行。导入需要访问该节点的 K3s containerd，必要时在 `k3s ctr` 前加 `sudo`。

```bash
sha256sum -c dongying_x4_cu128_amd64.tar.sha256
k3s ctr -n k8s.io images import dongying_x4_cu128_amd64.tar
k3s ctr -n k8s.io images ls | grep -F 'docker.io/library/dongying-superreso:x4-cu128'
unzip -n dongying_x4_training.zip 'dongying_x4/data/*'
mkdir -p "$PWD/dongying-runs"
printf 'DATA_ROOT=%s\nRUN_ROOT=%s\n' "$PWD/dongying_x4/data" "$PWD/dongying-runs"
```

记下 GPU 节点上的两个绝对路径，提交 Job 时使用。

## 查询集群和 GPU 节点

在 K3s 控制面，或在已配置有效 kubeconfig 且可访问集群 API 的机器上执行 `k3s kubectl`。如果 GPU 节点上 `k3s-agent` 活跃而 `k3s` 服务未运行，这台机器是 agent，镜像仍在 agent 上导入，Job 从有集群访问权限的机器提交。控制面上也可用 `k3s kubectl --kubeconfig /etc/rancher/k3s/k3s.yaml get nodes -o wide` 显式指定本机配置。[K3s 架构](https://docs.k3s.io/architecture) · [K3s 集群访问](https://docs.k3s.io/cluster-access)

```bash
k3s kubectl get nodes -o 'custom-columns=NODE:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
```

如果客户端尝试连接 `localhost:8080`，先确认当前机器已加载有效的 kubeconfig 和集群 context。可以直接回到控制面执行，或使用管理员为当前机器提供的 kubeconfig，通过 `KUBECONFIG` 指向该文件后执行查询和启动脚本。[kubectl 连接排查](https://kubernetes.io/docs/tasks/debug/debug-cluster/troubleshoot-kubectl/)

训练节点应当在 K3s 中暴露至少 2 个 `nvidia.com/gpu`。脚本会检测 `nvidia` RuntimeClass，存在时选用它，否则沿用集群默认运行时。集群使用其他 RuntimeClass 时可通过 `SR_RUNTIME_CLASS` 指定名称。数据和结果目录通过 `hostPath` 挂载，需位于同一个 GPU 节点。[K3s 离线导入](https://docs.k3s.io/add-ons/import-images) · [K3s NVIDIA 运行时](https://docs.k3s.io/advanced#nvidia-container-runtime) · [Kubernetes GPU 资源](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)

## 先确认双卡，再正式训练

在能访问集群 API 的机器上运行脚本。将 `GPU_NODE` 换成查到的 K3s 节点名，将 `DATA_ROOT` 和 `RUN_ROOT` 填成 GPU 节点上记录的绝对路径。冒烟任务读取少量真实样本并执行一次保存，`/runs/smoke` 对应 GPU 节点的结果目录下的 `smoke/`。

```bash
GPU_NODE='实际的 GPU 节点名'
DATA_ROOT='/GPU节点上的绝对路径/dongying_x4/data'
RUN_ROOT='/GPU节点上的绝对路径/dongying-runs'
SR_JOB_NAME=dongying-x4-smoke bash k3s_train.sh "$GPU_NODE" \
  "$DATA_ROOT" "$RUN_ROOT" \
  --epochs 1 --limit-train 16 --limit-val 4 --output /runs/smoke
k3s kubectl logs -f job/dongying-x4-smoke
```

确认冒烟任务结束后再启动正式训练。Job 申请同一节点上的 2 张 GPU，训练默认 60 轮，使用 BF16 和每卡批大小 4。

```bash
SR_JOB_NAME=dongying-x4-train bash k3s_train.sh "$GPU_NODE" \
  "$DATA_ROOT" "$RUN_ROOT"
k3s kubectl logs -f job/dongying-x4-train
```

默认用 CVPRW 2026 的 FraIR 适配 SwinIR-S ×4。可附加 `--model residual` 训练对照，并用 `--output /runs/dy_x4_residual` 单独保存结果。

正式结果写到 `dongying-runs/dy_x4/` 中的 `best.pt`、`last.pt` 和 `metrics.csv`。原 Job 停止后，可以用新 Job 名并附加 `--resume /runs/dy_x4/last.pt` 继续。训练设置保持和初次启动一致。

脚本从本地镜像启动，Job 使用 `imagePullPolicy: Never`。如需预览 Job 清单，在调用脚本前加 `SR_DRY_RUN=1`。

## 重建镜像

训练代码或依赖变化后，在已有 Docker 和 Buildx、能够联网的构建机上，从源码仓库根目录执行以下命令。固定标签与 `k3s_train.sh` 中引用的镜像一致。数据和训练结果由 K3s 挂载。

```bash
docker buildx build --platform linux/amd64 --load \
  -t docker.io/library/dongying-superreso:x4-cu128 .
docker image save -o dongying_x4_cu128_amd64.tar docker.io/library/dongying-superreso:x4-cu128
sha256sum dongying_x4_cu128_amd64.tar > dongying_x4_cu128_amd64.tar.sha256
```

把生成的 `.tar` 和 `.sha256` 传到 GPU 节点，按前面的流程重新校验并导入。新建的 Job 会使用这次导入的镜像。训练节点通过 K3s 的 containerd 导入和运行镜像，无需安装 Docker。 [Docker 无网镜像归档](https://docs.docker.com/reference/cli/docker/image/save/)
