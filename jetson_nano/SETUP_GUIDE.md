# Jetson Nano (Orin) — Setup Guide

All commands to set up CompOFA evaluation from scratch on a Jetson with JetPack 6.x (L4T R36.x).

## 1. Create Conda Environment

```bash
conda create -n compofa python=3.10 -y
conda activate compofa
```

## 2. Install System Dependencies

```bash
sudo apt-get -y update
sudo apt-get install -y libopenblas-dev
```

## 3. Install PyTorch (CUDA-enabled for Jetson)

Download the NVIDIA pre-built wheel for JetPack 6 + CUDA 12.4 + cuDNN 9:

```bash
# Download PyTorch wheel
wget -O torch-2.3.0-cp310-cp310-linux_aarch64.whl "https://nvidia.box.com/shared/static/zvultzsmd4iuheykxy17s4l2n91ylpl8.whl"

# Install
pip install ./torch-2.3.0-cp310-cp310-linux_aarch64.whl
```

> If the download URL doesn't work, find the latest wheel at:
> https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
> Look for **JetPack 6.0 + CUDA 12.4** section, Python 3.10

## 4. Make System CUDA/cuDNN Visible to Conda

```bash
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Make permanent:
echo 'export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
```

## 5. Install Remaining Dependencies

```bash
pip install "numpy<2" tqdm tensorboard Pillow torchvision
```

> If `torchvision` fails to install via pip, download the matching NVIDIA wheel:
> ```bash
> wget -O torchvision-0.18.0-cp310-cp310-linux_aarch64.whl "https://nvidia.box.com/shared/static/u0ziu01c0kyji4zz3gxam79181nebylf.whl"
> pip install ./torchvision-0.18.0-cp310-cp310-linux_aarch64.whl
> ```

## 6. Verify CUDA Works

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Version:', torch.__version__)"
```

Expected output:
```
CUDA: True
Version: 2.3.0
```

## 7. Run the Eval Script

```bash
cd ~/Tejas/compOFA\ Code

# Simple version
PYTHONPATH=$(pwd) python3 jetson_nano/eval_max_calibrated_jetson.py \
  -n "ofa/checkpoints/model_best_compofa_simple_elastic.pth.tar" \
  --imagenet_path "/path/to/imagenet/Data/CLS-LOC/" \
  -b 16

# Optimized version (FP16 + latency measurement)
PYTHONPATH=$(pwd) python3 jetson_nano/eval_max_calibrated_jetson_optimized.py \
  -n "ofa/checkpoints/model_best_compofa_simple_elastic.pth.tar" \
  --imagenet_path "/path/to/imagenet/Data/CLS-LOC/" \
  --fp16 --image-size 224 -b 16
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `libcudnn.so.8: not found` | Wrong PyTorch wheel — use the CUDA 12.4 wheel (cuDNN 9) |
| `CUDA: False` | LD_LIBRARY_PATH not set (step 4) |
| `Numpy is not available` | `pip install "numpy<2"` |
| OOM during eval | Lower batch size: `-b 8` |
| `Using CPU` | PyTorch installed from regular pip (CPU-only) — reinstall with NVIDIA wheel |
