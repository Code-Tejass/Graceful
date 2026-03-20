# Jetson Nano CUDA Port of eval_max_calibrated.py

Port the Mac MPS-only `eval_max_calibrated.py` to run on Jetson Nano (CUDA). Two files: one simple port, one fully optimized. Both go in this `jetson_nano/` folder.

## Source File Reference

The original file to port is [eval_max_calibrated.py](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/eval_max_calibrated.py) (107 lines). It:
1. Loads an OFAMobileNetV3 model with CompOFA compound search
2. Sets the **max subnet** (ks=7, e=6, d=4)
3. Calibrates BatchNorm running statistics via `RunManager.reset_running_statistics()`
4. Validates on ImageNet and reports Top-1/Top-5 accuracy

## Key Porting Concerns

1. **Device detection** — Current script only checks MPS. Jetson needs CUDA path.
2. **`nn.DataParallel` in `RunManager.validate()`** — Line 328-329 of `ofa/imagenet_codebase/run_manager/run_manager.py` wraps net in `DataParallel`. This works fine on CUDA (Jetson has 1 GPU).
3. **`RunManager.__init__`** — Already has CUDA detection (line 150 of run_manager.py). Will auto-detect CUDA on Jetson. Use `no_gpu=False` (default).
4. **Memory** — Jetson Nano has 4GB shared RAM. Batch size must drop from 64 → 16 or lower. BN calibration (`set_running_statistics` in `ofa/elastic_nn/utils.py`) does `deepcopy` of model — doubles memory briefly.
5. **MPS import** — `import torch.backends.mps` will fail on Jetson (no MPS module on JetPack). Must remove.

---

## Files to Create

### File 1: `eval_max_calibrated_jetson.py` — Simple Device Switch

Minimal changes from original `eval_max_calibrated.py`:

| Change | Original (Mac) | Jetson Port |
|--------|----------------|-------------|
| MPS import | `import torch.backends.mps` | **Remove this line** |
| Device detection | `torch.backends.mps.is_available()` → `'mps'` | `torch.cuda.is_available()` → `'cuda'` |
| Batch size default | 64 | **16** (safe for 4GB shared RAM) |
| Workers default | 4 | **2** (ARM CPU is slower) |
| Model `.to()` | `.to('mps')` | `.to('cuda')` |
| `RunManager` `no_gpu` | `no_gpu=(args.device == 'cpu')` | Same pattern, but CUDA detected automatically |

Everything else stays identical — same model init (`OFAMobileNetV3` with `compound=True, fixed_kernel=False`), same `set_active_subnet(ks=7, e=6, d=4)`, same BN calibration, same validation.

---

### File 2: `eval_max_calibrated_jetson_optimized.py` — Full Optimization

All simple-port changes above, **plus** the following features:

#### FP16 Mixed Precision (`--fp16` flag)
- Wrap the validation forward pass in `torch.cuda.amp.autocast()`
- BN calibration also runs inside autocast for memory savings
- BN layers auto-stay FP32 (PyTorch handles this internally)
- Accuracy impact: negligible (<0.2%), typically zero for inference
- Memory savings: ~50% reduction, speed: ~1.5-2× faster

#### Memory Management
- Call `torch.cuda.empty_cache()` after BN calibration completes
- Use `del` to clean up intermediate tensors (forward_model in BN calibration)
- Add `--bn-batch-size` flag (default 50, original is 100) for tuning BN calibration batch
- Print GPU memory stats: `torch.cuda.memory_allocated()` and `torch.cuda.max_memory_allocated()`

#### Latency Measurement
- Add GPU-synchronized timing using `torch.cuda.Event(enable_timing=True)`
- Run a warm-up pass (10 batches) before timing to exclude JIT/CUDA compilation overhead
- Report metrics at the end:
  - Total evaluation time (seconds)
  - Throughput (images/sec)
  - Average latency (ms/image)

#### Variable Resolution (`--image-size` flag)
- Default: 224 (same as original)
- Options: 128, 160, 192, 224
- CompOFA natively supports this via `run_config.data_provider.assign_active_img_size()`
- Lower resolutions use less memory and run faster — useful for Jetson benchmarking

#### Jetson-Specific Info
- Print power mode if `/sys/devices/system/cpu/cpufreq/policy0/scaling_governor` exists
- Enable `torch.backends.cudnn.benchmark = True` for optimized conv kernel selection
- Summary printout at end with all configuration and results

---

### File 3: `README.md` — Instructions for AI and Human Users

Include:
- What each file does and when to use which
- Run commands:
  ```bash
  # Simple version
  python eval_max_calibrated_jetson.py -n /path/to/checkpoint.pth --imagenet_path /path/to/imagenet

  # Optimized version with FP16 and timing
  python eval_max_calibrated_jetson_optimized.py -n /path/to/checkpoint.pth --imagenet_path /path/to/imagenet --fp16 --image-size 224
  ```
- Jetson Nano constraints (4GB RAM, Maxwell 128-core GPU, JetPack PyTorch)
- Differences from Mac version
- Troubleshooting: OOM → lower batch size, lower image size, or enable FP16

## Verification

Since this Mac cannot run CUDA, verify with:
- `python -m py_compile <file>` for syntax checking
- Full runtime testing must happen on the Jetson Nano itself
