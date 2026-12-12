# Kimodo API

[English](README.en.md) · [Blender 插件](https://github.com/Moeary/Blender-Kimodo-NeDO) · [API 协议](docs/API.md) · [验证记录](docs/VALIDATION.md) · [昇腾实验](https://huggingface.co/Moear/Kimodo-Ascend)

用英文描述动作，按需指定首帧或首尾姿态，在浏览器预览 30 fps 的 SOMA-77 动作，下载标准 T 姿态 BVH 或 NumPy 数据。服务基于 NVIDIA [Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2)，优先选择 NVIDIA CUDA，也支持独立的昇腾 ARM64 环境。每个进程只用一张可见设备，单队列串行推理。

![Kimodo API 浏览器中的动作预览](docs/web.png)

## 先准备模型访问权限

使用有权下载下列文件的 Hugging Face 账户。请先在对应页面阅读条款、申请访问，并确认账户已获授权。

| 用途 | 官方来源 |
| --- | --- |
| 动作模型 | [NVIDIA Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) |
| 文本基础模型 | [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) |
| 两份 LLM2Vec 适配器 | [MNTP](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp) · [Supervised](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised) |

仓库和镜像均不含模型。准备工具按[文件清单](kimodo_api/assets.json)固定四个版本，下载 29 个文件，合计约 17.55 GB，另需预留运行环境、缓存和工作内存。已有文件逐个核验 SHA-256。校验不符时会停止并保留原文件。下载后可把整个 `weights/` 目录复制到离线机器。不要把模型或访问令牌提交到 Git。

```bash
git clone https://github.com/Moeary/Kimodo-API.git
cd Kimodo-API
```

## 已验证的镜像与性能

在 Ascend 910C 上用 Docker Compose 部署公开镜像，生成 90 帧、30 步的动作。首次请求用时 **52.44 秒**，含文件校验和加载 8B 编码器。相同提示词命中缓存后，纯文本、30 骨首帧、77 骨首尾帧各测 3 次，完整 BVH 下载的本机中位耗时分别为 **494.8、503.2、503.4 毫秒**。更换提示词需重新编码。对照数据与复测请求见 [Hugging Face](https://huggingface.co/Moear/Kimodo-Ascend)。

[镜像清单](docs/images.json)列出构建记录与摘要。两个平台均已匿名拉取。CUDA 镜像在无 GPU 的 CI 环境通过首次安装和离线重启测试，NVIDIA 实卡推理使用 Pixi 源码环境验证。两张不同的昇腾卡分别运行本服务和 [NeDO-API](https://github.com/Moeary/NeDO-API)，已通过 [Blender 动作驱动布料测试](https://github.com/Moeary/Blender-Kimodo-NeDO/blob/main/docs/validation.md)。

如需锁定复测版本，在仓库根目录的 Bash 中先执行 `export COMPOSE_FILE=compose.yaml:compose.verified.yaml`，让 [Compose 覆盖文件](compose.verified.yaml)按摘要选择镜像。下文中的 `image=ghcr.io/…` 一行相应换成 `image=$(docker compose --profile cuda config --images)` 或 `image=$(docker compose --profile ascend config --images)`。恢复标签方式用 `unset COMPOSE_FILE`。

## NVIDIA CUDA · Linux x86-64

推荐先在有 NVIDIA 驱动、Docker Compose v2 与 NVIDIA Container Toolkit 的机器运行。示例用普通用户和 Bash。在挂载时请沿用同一 UID、GID 与命名卷。权重挂载在推理阶段只读。下方使用预构建镜像。需要本地构建时，将拉取步骤改为 `docker build -f Dockerfile.cuda -t "$image" .`，昇腾端使用 `Dockerfile.ascend`。

```bash
export KIMODO_UID=$(id -u) KIMODO_GID=$(id -g)
export WEIGHTS_DIR="$PWD/weights"
mkdir -p "$WEIGHTS_DIR"
image=ghcr.io/moeary/kimodo-api:cuda
docker pull "$image"
docker run --rm --user "$KIMODO_UID:$KIMODO_GID" \
  -v kimodo-cuda-runtime:/opt/kimodo/.pixi "$image" init
```

CUDA 启动镜像只包含项目、Pixi、锁文件、选定的上游代码与编译好的 MotionCorrection。`init` 在本机按锁下载 Python、PyTorch 2.8.0+cu128 和 CUDA 运行库，首次需要联网。`weights` 和 `serve` 也会自动执行初始化。相同版本启动可复用本地卷，锁变更后会重新检查。离线前请先在目标机器完成初始化和权重准备。

```bash
read -rsp 'Hugging Face read token: ' HF_TOKEN
export HF_TOKEN
docker run --rm --user "$KIMODO_UID:$KIMODO_GID" -e HF_TOKEN \
  -v kimodo-cuda-runtime:/opt/kimodo/.pixi \
  -v "$WEIGHTS_DIR:/weights" "$image" weights
unset HF_TOKEN
docker run --rm --network none --user "$KIMODO_UID:$KIMODO_GID" \
  -v kimodo-cuda-runtime:/opt/kimodo/.pixi \
  -v "$WEIGHTS_DIR:/weights:ro" "$image" weights --verify
```

先用 `nvidia-smi` 选一张空闲卡。下面的 `API_TOKEN` 是自己生成并保管的服务口令，与 Hugging Face 令牌分开。Compose 通过 secret 文件传给服务。

```bash
read -rsp 'Kimodo API bearer token: ' API_TOKEN
export API_TOKEN
export CUDA_DEVICE_ID=0
docker compose --profile cuda up --pull never cuda
```

打开 [本地页面](http://127.0.0.1:18682)，输入服务口令。首次请求会再次核验所有文件并加载模型，可能需要数分钟。请勿删除 `kimodo-cuda-runtime` 卷，除非计划重新安装。不同用户或不兼容版本应使用独立卷，并同步调整 `KIMODO_CUDA_VOLUME` 和上面的 `-v` 参数。

## 昇腾 · Linux ARM64

镜像预装独立的 Pixi、PyTorch 2.12.0+cpu 和 torch-npu 2.12.0.post3，需外接匹配的驱动与 CANN。已验证的组合为 A3 和 CANN 9.2.1。ARM64 的 MotionCorrection 通过 SIMDe 编译。选择一颗空闲物理芯片，只将这颗芯片及必需的管理设备映射给容器。进程内地址是 `npu:0`。

```bash
export KIMODO_UID=$(id -u) KIMODO_GID=$(id -g)
export WEIGHTS_DIR="$PWD/weights"
mkdir -p "$WEIGHTS_DIR"
image=ghcr.io/moeary/kimodo-api:ascend
docker pull "$image"
read -rsp 'Kimodo API bearer token: ' API_TOKEN
export API_TOKEN
export CANN_ROOT=/usr/local/Ascend/cann-9.2.1
```

如果尚未准备模型，可执行下面的命令。准备权重不占用芯片。

```bash
read -rsp 'Hugging Face read token: ' HF_TOKEN
export HF_TOKEN
docker run --rm --user "$KIMODO_UID:$KIMODO_GID" -e HF_TOKEN \
  -v "$WEIGHTS_DIR:/weights" "$image" weights
unset HF_TOKEN
docker run --rm --network none --user "$KIMODO_UID:$KIMODO_GID" \
  -v "$WEIGHTS_DIR:/weights:ro" "$image" weights --verify
```

选择一种 CANN 来源。

* 宿主已有完整安装时执行 `export ASCEND_CANN_PATH=/usr/local/Ascend`。此目录应包含 `cann-9.2.1/set_env.sh`。
* 只有宿主驱动时，可从有权使用且本地已有的 CANN 镜像一次性导入。执行下面两条命令。导入服务无网络，不拉取镜像，只写空卷。更换版本请指定新的 `KIMODO_CANN_VOLUME`。

```bash
export CANN_IMAGE=quay.io/ascend/vllm-ascend:v0.32.0rc1-a3
docker compose --profile cann-init run --rm cann-init
```

```bash
npu-smi info
read -rp 'Idle physical chip ID: ' ASCEND_DEVICE_ID
export ASCEND_DEVICE_ID
export ASCEND_DEVICE_GID=$(stat -c '%g' "/dev/davinci$ASCEND_DEVICE_ID")
docker compose --profile ascend up --pull never ascend
```

仅启动一个服务。两种配置都只向宿主 `127.0.0.1:18682` 发布端口。远程使用可在客户端执行 `ssh -NT -L 18682:127.0.0.1:18682 user@host`。对公网服务请另配 HTTPS、访问限制并保留原 Host。

## 从源码运行

Linux 需 Git、curl、Bash、支持 AVX 的 x86-64 或 ARM64、glibc 2.34 及以上和 C++ 编译器。脚本将校验过的 Pixi 0.86.0 安装到当前仓库。上游代码固定到 [e1c219c](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954)，保持独立检出。昇腾端应在仅暴露一颗芯片、已加载对应 CANN 环境的容器执行。

```bash
bash scripts/install-pixi.sh
bash scripts/upstream.sh
.tools/pixi install --locked --all
.tools/pixi run --locked -e build correction
.tools/pixi run --locked test
read -rsp 'Hugging Face read token: ' HF_TOKEN
export HF_TOKEN
.tools/pixi run --locked weights
unset HF_TOKEN
.tools/pixi run --locked weights --verify
.tools/pixi run --locked serve
```

### Windows x64 · 实验性 CUDA 路径

使用 PowerShell 7.3 及以上、Git 和 PATH 中可用的原生 MinGW-w64 `g++.exe`。原生扩展使用 w64devkit GCC 13.2.0 编译并通过上游测试。首选部署仍是上面的 Linux 方案。Windows 锁定 PyTorch 2.14.1+cu126。请使用较短的目录路径。已有模型可设置 `$env:WEIGHTS_DIR` 指向完整目录。新下载可先执行 `.\.tools\pixi.exe run --locked hf auth login`，然后执行 `.\.tools\pixi.exe run --locked weights`。

```powershell
pwsh -NoProfile -File scripts/install-pixi.ps1
pwsh -NoProfile -File scripts/upstream.ps1
.\.tools\pixi.exe install --locked --all
.\.tools\pixi.exe run --locked -e build correction
.\.tools\pixi.exe run --locked test
.\.tools\pixi.exe run --locked weights --verify
.\.tools\pixi.exe run --locked serve
```

## 配置与接口

| 变量 | 默认值和用途 |
| --- | --- |
| `HOST`、`PORT` | 源码服务默认 `127.0.0.1`、`18682`。Compose 用 `KIMODO_PORT` 设置宿主端口。 |
| `API_TOKEN`、`API_TOKEN_FILE` | 二选一。非回环监听必须设置。配置后所有 API 请求均需 `Authorization: Bearer …`，静态页面可公开加载。 |
| `KIMODO_DEVICE` | `auto` 优先 CUDA，再查找单颗昇腾。可显式选 `cuda`、`ascend` 或调试用 `cpu`。没有可用设备时报告 `unavailable`。 |
| `KIMODO_ENCODER_DEVICE` | `auto` 时，CUDA 剩余显存低于 20 GiB 使用 CPU 编码。可用 `same` 或 `cpu` 覆盖。CPU 也要有足够内存加载 8B。 |
| `KIMODO_CACHE_SIZE` | 默认 128。仅在内存保留归一化提示词的摘要和向量。设 0 可关闭。 |
| `WEIGHTS_DIR` | 默认当前目录的 `weights/`。包含 `Kimodo-SOMA-RP-v1.2/` 和 `encoder/{base,mntp,supervised}/`。 |

`GET /health` 提供模型名与 `loaded` 状态，`GET /v1/info` 提供运行设备和队列信息。`POST /v1/generate` 返回任务 ID，`GET /v1/jobs/{id}` 查询进度，`GET /v1/jobs/{id}/result?format=bvh` 下载结果。`DELETE /v1/jobs/{id}` 可取消任务或释放完成的结果。每个进程允许 1 个执行中任务和 8 个等待任务，最多保留 16 个终态任务、900 秒。

下例适用于未配置令牌的本机源码服务。旧 Blender 客户端继续使用同步接口。容器模式请使用支持 Bearer 的新版插件。

```bash
curl -f 'http://127.0.0.1:18682/generate?format=bvh' \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A person walks.","duration":3,"steps":30,"seed":42}' \
  -o walk.bvh
```

`constraints` 接受一个或多个 `fullbody` 组，使用 30 或 77 骨局部旋转向量（弧度）和髋位置（米，Y 轴向上）。首尾关键帧的索引是 0 和总帧数减 1。采样后运行 MotionCorrection，并将剩余位置和旋转偏差平滑分摊到相邻最多 8 帧。手指使用 77 骨约束时可保留指定姿态。跨度过大的关键帧仍可能出现滑步或不自然的过渡。BVH 为厘米制，使用标准 T 姿态绑定，无额外静止帧。参见[完整示例](docs/API.md)与[误差和计时](docs/VALIDATION.md)。

项目采用 [Apache-2.0](LICENSE)。上游、模型、驱动和运行库分别适用各自条款，见[第三方来源](THIRD_PARTY.md)。
