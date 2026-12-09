# 本机环境记录与 GPU 版 PyTorch 安装指南

本文记录这台电脑运行本教程所需的硬件信息、推荐软件版本和完整安装步骤。项目根目录为：

```text
/home/linux/note/how-to-train-your-gpt-zh
```

## 1. 本机电脑信息

| 项目 | 本机信息 |
|---|---|
| 操作系统 | Ubuntu 24.04.4 LTS |
| 系统架构 | x86_64（64 位） |
| Linux 内核 | 6.17.0-35-generic |
| CPU | Intel Core i7-14700KF，20 核 28 线程 |
| 内存 | 约 62 GiB |
| 系统盘 | 426 GiB，记录时可用约 359 GiB |
| GPU | NVIDIA GeForce RTX 4060 |
| 显存 | 8188 MiB，约 8 GB |
| NVIDIA 驱动 | 580.159.03 |
| 驱动最高支持 | CUDA 13.0 |
| 系统 Python | Python 3.12.3 |
| Python 路径 | `/usr/bin/python3` |
| 系统 pip | 24.0 |

可以使用以下命令重新检查主要信息：

```bash
python3 --version
nvidia-smi
free -h
df -h /
```

注意：本机 RTX 4060 是 **8 GB 显存**，不要直接按教程表格中的 12 GB 显存估算可训练的模型。训练时如果出现显存不足，优先减小 `batch_size`。

## 2. 推荐安装的版本

| 软件 | 推荐版本 | 原因 |
|---|---|---|
| Python | **直接使用现有的 3.12.3** | PyTorch 官方支持 Python 3.10～3.14，无需另装 Python |
| PyTorch | **2.14.1+cu130** | 满足项目 `torch>=2.0` 的要求，并提供 NVIDIA GPU 支持 |
| PyTorch CUDA 运行库 | **13.0，由 PyTorch 安装包携带** | 与本机驱动支持的 CUDA 13.0 匹配 |
| 其他依赖 | 当前兼容版本 | 安装 `tiktoken`、`datasets`、`numpy`、`matplotlib` 和 `jupyter` |

`chapters/01_setup.md` 中显示的 `PyTorch 2.1.0` 只是示例输出，不是必须安装的版本。

本教程只使用 `torch`，不需要安装 `torchvision` 或 `torchaudio`。

### CUDA 版本需要怎样理解

`nvidia-smi` 显示的 `CUDA Version: 13.0` 表示当前 NVIDIA **驱动最高支持 CUDA 13.0**，不表示电脑已经安装了 CUDA Toolkit 13.0。

通过下面的 PyTorch 官方 wheel 安装时，运行所需的 CUDA 库会随 PyTorch 一起安装。因此：

- 不需要另外安装 CUDA Toolkit。
- 不需要为了匹配版本而运行 `nvcc`。
- 不要随意降级当前已经能识别显卡的 NVIDIA 驱动。

## 3. 完整安装步骤

### 第 1 步：进入项目目录

```bash
cd /home/linux/note/how-to-train-your-gpt-zh
```

### 第 2 步：创建虚拟环境

```bash
python3 -m venv gpt_env
```

虚拟环境位于项目的 `gpt_env/` 目录中，安装的包不会影响系统 Python。

仅当这一步提示缺少 `venv` 或 `ensurepip` 时，才需要安装 Ubuntu 的 venv 支持：

```bash
sudo apt update
sudo apt install python3.12-venv
```

安装后重新执行 `python3 -m venv gpt_env`。

### 第 3 步：激活虚拟环境

```bash
source gpt_env/bin/activate
```

激活后，终端提示符通常会出现 `(gpt_env)`。检查正在使用的 Python：

```bash
which python
python --version
```

`which python` 应指向：

```text
/home/linux/note/how-to-train-your-gpt-zh/gpt_env/bin/python
```

后续安装和运行教程前，都要先激活这个虚拟环境。

### 第 4 步：升级虚拟环境中的 pip

```bash
python -m pip install --upgrade pip
```

使用 `python -m pip` 可以确保 pip 把软件包装进当前虚拟环境，而不是其他 Python 环境。

### 第 5 步：安装 GPU 版 PyTorch

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

这里的关键是：

- `torch==2.14.1`：安装明确版本，便于以后复现环境。
- `--index-url .../cu130`：从 PyTorch 官方 CUDA 13.0 软件源下载 GPU 版本。

不要在同一环境中再执行 CPU 版 PyTorch 的安装命令，否则可能覆盖 GPU 版本。

### 第 6 步：安装教程的其他依赖

```bash
python -m pip install tiktoken datasets numpy matplotlib jupyter
```

项目根目录的 `requirements.txt` 配置了 PyTorch CPU 软件源：

```text
--extra-index-url https://download.pytorch.org/whl/cpu
```

因此，全新环境中不要只依赖 `pip install -r requirements.txt` 来安装 GPU 版 PyTorch。按照本文顺序先安装 `cu130` 版本，再安装其他依赖，可以避免装错版本。

如果 PyPI 下载较慢，可以为其他依赖使用清华镜像：

```bash
python -m pip install tiktoken datasets numpy matplotlib jupyter \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 4. 验证安装和 GPU 计算

### 第 1 步：检查版本和 GPU 识别

```bash
python - <<'PY'
import sys
import torch

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", torch.cuda.get_device_properties(0).total_memory / 1024**3, "GiB")
PY
```

关键预期结果：

```text
PyTorch: 2.14.1+cu130
PyTorch CUDA: 13.0
CUDA available: True
GPU: NVIDIA GeForce RTX 4060
```

### 第 2 步：执行一次真实 GPU 矩阵计算

```bash
python - <<'PY'
import torch

assert torch.cuda.is_available(), "PyTorch 无法使用 GPU"

x = torch.rand(1000, 1000, device="cuda")
y = x @ x
torch.cuda.synchronize()

print("GPU 矩阵计算成功:", y.shape)
print("计算结果所在设备:", y.device)
PY
```

预期输出：

```text
GPU 矩阵计算成功: torch.Size([1000, 1000])
计算结果所在设备: cuda:0
```

只有 `import torch` 成功并不能证明 GPU 可用；看到 `CUDA available: True` 且矩阵计算成功，才说明环境可以正常使用显卡。

## 5. 以后每次使用

每次打开新终端后执行：

```bash
cd /home/linux/note/how-to-train-your-gpt-zh
source gpt_env/bin/activate
```

使用结束后，可以退出虚拟环境：

```bash
deactivate
```

如果在 VS Code、Cursor 或其他 IDE 中运行代码，把项目的 Python 解释器选择为：

```text
/home/linux/note/how-to-train-your-gpt-zh/gpt_env/bin/python
```

## 6. 常见问题

### `torch.cuda.is_available()` 返回 `False`

先确认当前终端已经激活虚拟环境：

```bash
which python
python -m pip show torch
nvidia-smi
```

检查要点：

1. `which python` 必须指向项目中的 `gpt_env/bin/python`。
2. `nvidia-smi` 必须能显示 RTX 4060。
3. `python -m pip show torch` 显示的应该是刚安装的 PyTorch。
4. 如果装成了 CPU 版，在激活虚拟环境后重新执行本文第 5 步的 `cu130` 安装命令。

### 训练时提示 `CUDA out of memory`

这表示 GPU 显存不足，不是 CUDA 安装失败。本机显卡只有约 8 GB 显存，而且桌面程序也会占用一部分显存。

优先采取以下措施：

1. 减小训练配置中的 `batch_size`。
2. 关闭占用显存的其他程序。
3. 使用 `nvidia-smi` 查看当前显存占用。

### 使用 `datasets` 下载数据时连接 Hugging Face 失败

可在当前终端设置镜像后再运行下载或训练代码：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

这个设置只对当前终端生效；新开终端后需要重新设置。

### 提示 `externally-managed-environment`

通常是因为没有激活虚拟环境，尝试直接修改了 Ubuntu 的系统 Python。不要使用 `sudo pip` 或强制破坏系统环境，回到项目目录并执行：

```bash
source gpt_env/bin/activate
```

然后重新运行安装命令。

## 7. 官方参考

- [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)
- [PyTorch 各版本与 CUDA 安装命令](https://pytorch.org/get-started/previous-versions/)
- [本教程第 1 章：环境和工具](../chapters/01_setup.md)
