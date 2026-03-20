# Jetson Nano Port: OFA MobileNetV3 Evaluation

This folder contains ports of `eval_max_calibrated.py` specifically optimized for the NVIDIA Jetson Nano (4GB).

## Files

### 1. `eval_max_calibrated_jetson.py`
A simple, direct port of the original Mac script.
- **Device:** Switched from MPS to CUDA.
- **Defaults:** Lowered batch size (16) and workers (2) to fit in 4GB shared RAM.
- **Usage:**
  ```bash
  python eval_max_calibrated_jetson.py -n /path/to/checkpoint.pth --imagenet_path /path/to/imagenet
  ```

### 2. `eval_max_calibrated_jetson_optimized.py`
A fully optimized version for benchmarking and production-like evaluation on Jetson.
- **FP16 Mixed Precision:** Uses `torch.cuda.amp` for faster inference and ~50% less memory.
- **Latency Measurement:** High-precision GPU-synchronized timing (ms/image and images/sec).
- **Memory Management:** Explicit cache clearing and memory tracking to prevent OOM.
- **Variable Resolution:** Easily test different image sizes (128, 160, 192, 224).
- **Usage:**
  ```bash
  # Run with FP16 and standard resolution
  python eval_max_calibrated_jetson_optimized.py -n /path/to/checkpoint.pth --imagenet_path /path/to/imagenet --fp16 --image-size 224
  ```

## Key Configuration for Jetson Nano

| Parameter | Recommended Value | Reason |
|-----------|-------------------|--------|
| Batch Size (`-b`) | 8 - 16 | Jetson Nano has 4GB *shared* RAM (CPU+GPU). |
| Workers (`-j`) | 2 | The Quad-core ARM A57 is the bottleneck for data loading. |
| FP16 | Enabled | Significant speedup on Maxwell GPU with lower memory pressure. |
| Image Size | 160 or 192 | If 224 is too slow or causes OOM. |

## Troubleshooting

- **Out of Memory (OOM):**
  - Reduce `--batch-size` to 8 or 4.
  - Enable `--fp16`.
  - Reduce `--image-size` to 160.
  - Ensure no other heavy processes are running (e.g., a desktop GUI).
- **Slow Loading:**
  - ImageNet should ideally be on an SSD (via USB 3.0) rather than the SD card.
  - Increase `--workers` to 4 if CPU utilization is low, but watch for OOM.

## Performance Tips
Set the Jetson to "Max Power" mode before running:
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```
