#!/usr/bin/env python3
"""Measure how much memory each selected CompOFA subnet uses on the Jetson.

What it reports, per model and batch size
-----------------------------------------
  weights_mb          parameters + buffers of the subnet (architecture only)
  resident_alloc_mb   GPU memory held by PyTorch once the subnet is loaded
  peak_alloc_mb       PyTorch's peak live allocation during inference
  peak_reserved_mb    peak memory PyTorch's caching allocator held from CUDA
  context_mb          system RAM taken by importing torch + the CUDA context,
                      before any model is loaded
  sys_used_delta_mb   system RAM in use after inference minus before the process
                      imported torch — the process's whole footprint on the
                      Jetson's shared CPU/GPU memory
  rss_peak_mb         the process's peak resident set (VmHWM)

On a Jetson the CPU and GPU share one pool of RAM, so sys_used_delta_mb is the
number that answers "how much of the board's memory does this cost". The CUDA
allocations do not reliably show up in RSS, which is why that column alone is
not enough.

How it measures
---------------
The supernet is loaded once and each selected subnet is extracted to a small
file. Every subnet is then measured in its own fresh Python process, so one
model's cached allocations, cuDNN workspaces and leftover heap never leak into
the next model's numbers — and the deployed node, like each child, holds one
subnet and never the supernet. Inference uses random input (no dataset needed)
with cudnn.benchmark on and FP32, matching measure_energy.py,
whose RunManager turns benchmark mode on.

Usage (from the repo root on the Jetson)
----------------------------------------
    PYTHONPATH=$(pwd) python3 jetson/measure_memory.py \
        -n ofa/checkpoints/model_best_compofa_simple_elastic.pth.tar

    # Batch sizes default to 1 (deployment, one image) and 16 (the batch the
    # energy numbers were measured at). One model only:
    PYTHONPATH=$(pwd) python3 jetson/measure_memory.py \
        -n ofa/checkpoints/model_best_compofa_simple_elastic.pth.tar --model_id 12

Run it on an otherwise quiet system: sys_used_delta_mb is read from
/proc/meminfo, so anything else allocating at the same time shows up in it.
Copy the output CSV off the device afterwards.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time


# Compound rule: stage depth -> per-block expansion ratio. Copied from
# measure_energy.py so the subnets match the ones whose energy
# was measured.
WIDTH_MAP = {2: 3, 3: 4, 4: 6}
BLOCKS_PER_STAGE = 4

SELECTED_MODELS = {
    2:  ('D=11 W=36',  [2, 2, 2, 2, 3]),
    6:  ('D=13 W=54',  [2, 2, 2, 3, 4]),
    8:  ('D=14 W=60',  [2, 2, 3, 3, 4]),
    12: ('D=15 W=72',  [2, 2, 3, 4, 4]),
    17: ('D=17 W=90',  [2, 3, 4, 4, 4]),
    20: ('D=19 W=108', [3, 4, 4, 4, 4]),
}

MB = 1024 ** 2

CSV_FIELDS = [
    'timestamp', 'device_model', 'power_mode', 'model_id', 'footprint',
    'params_m', 'weights_mb', 'batch_size', 'image_size', 'passes',
    'context_mb', 'resident_alloc_mb', 'peak_alloc_mb', 'peak_reserved_mb',
    'sys_used_delta_mb', 'rss_peak_mb',
]


def build_expand_list(depth_per_stage):
    e_list = []
    for d in depth_per_stage:
        e_list.extend([WIDTH_MAP[d]] * BLOCKS_PER_STAGE)
    return e_list


def _read_kv(path):
    """Parse a /proc file of 'Key:   value kB' lines into {key: MB}."""
    try:
        with open(path) as f:
            out = {}
            for line in f:
                key, _, rest = line.partition(':')
                parts = rest.split()
                if parts and parts[0].isdigit():
                    out[key] = int(parts[0]) / 1024.0   # kB -> MB
            return out
    except OSError:
        return {}


def sys_used_mb():
    """System RAM in use (MemTotal - MemAvailable), or None off-Linux."""
    m = _read_kv('/proc/meminfo')
    if 'MemTotal' in m and 'MemAvailable' in m:
        return m['MemTotal'] - m['MemAvailable']
    return None


def _delta(after, before):
    if after is None or before is None:
        return None
    return after - before


def collect_environment():
    """Board name and power mode, recorded next to each measurement."""
    try:
        with open('/proc/device-tree/model') as f:
            model = f.read().strip('\x00 \n')
    except OSError:
        model = 'unknown'
    try:
        mode = ' '.join(subprocess.run(['nvpmodel', '-q'], capture_output=True,
                                       text=True).stdout.split())
    except OSError:
        mode = 'unknown'
    return {'device_model': model, 'power_mode': mode or 'unknown'}


# ── Child process: measure one subnet ────────────────────────────────────────

def measure_subnet(subnet_path, batch_sizes, image_size, passes, device_name):
    """Runs in a fresh process. Torch is imported here, after the baseline
    reading, so context_mb captures the cost of torch + CUDA itself."""
    sys_before = sys_used_mb()

    import torch
    use_cuda = device_name == 'cuda'
    if use_cuda:
        if not torch.cuda.is_available():
            raise SystemExit('ERROR: CUDA is not available on this board.')
        torch.cuda.init()
        torch.zeros(1, device='cuda')
        torch.cuda.synchronize()
        torch.backends.cudnn.benchmark = True
    device = torch.device(device_name)
    sys_after_context = sys_used_mb()

    subnet = torch.load(subnet_path, map_location='cpu', weights_only=False)
    params = sum(t.numel() for t in subnet.parameters())
    weight_bytes = (sum(t.numel() * t.element_size() for t in subnet.parameters())
                    + sum(t.numel() * t.element_size() for t in subnet.buffers()))
    subnet.to(device).eval()
    if use_cuda:
        torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() / MB if use_cuda else None

    rows = []
    for b in batch_sizes:
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        x = torch.randn(b, 3, image_size, image_size, device=device)
        with torch.no_grad():
            for _ in range(passes):
                subnet(x)
        if use_cuda:
            torch.cuda.synchronize()
        rows.append({
            'params_m': round(params / 1e6, 3),
            'weights_mb': round(weight_bytes / MB, 2),
            'batch_size': b,
            'context_mb': _round(_delta(sys_after_context, sys_before)),
            'resident_alloc_mb': _round(resident),
            'peak_alloc_mb': _round(torch.cuda.max_memory_allocated() / MB
                                    if use_cuda else None),
            'peak_reserved_mb': _round(torch.cuda.max_memory_reserved() / MB
                                       if use_cuda else None),
            'sys_used_delta_mb': _round(_delta(sys_used_mb(), sys_before)),
            'rss_peak_mb': _round(_read_kv('/proc/self/status').get('VmHWM')),
        })
        del x
    return rows


def _round(v):
    return None if v is None else round(v, 1)


# ── Parent process: extract subnets, run one child per model ─────────────────

def extract_subnets(net_path, model_ids, out_dir):
    import torch
    from ofa.elastic_nn.modules.dynamic_op import DynamicSeparableConv2d
    DynamicSeparableConv2d.KERNEL_TRANSFORM_MODE = 1
    from ofa.elastic_nn.networks import OFAMobileNetV3

    print('  Building OFAMobileNetV3 (compound mode) ...', flush=True)
    net = OFAMobileNetV3(
        n_classes=1000, dropout_rate=0, width_mult_list=1.0,
        ks_list=[3, 5, 7], expand_ratio_list=[3, 4, 6], depth_list=[2, 3, 4],
        compound=True, fixed_kernel=False,
    )
    print(f'  Loading weights from {net_path} ...', flush=True)
    checkpoint = torch.load(net_path, map_location='cpu')
    net.load_weights_from_net(checkpoint.get('state_dict', checkpoint))

    paths = {}
    for mid in model_ids:
        d = SELECTED_MODELS[mid][1]
        net.set_active_subnet(ks=7, e=build_expand_list(d), d=d)
        subnet = net.get_active_subnet(preserve_weight=True)
        paths[mid] = os.path.join(out_dir, f'subnet_{mid}.pt')
        torch.save(subnet, paths[mid])
    return paths


def run_child(subnet_path, args):
    cmd = [sys.executable, os.path.abspath(__file__), '--worker', subnet_path,
           '--batch-sizes', ','.join(map(str, args.batch_sizes)),
           '--image-size', str(args.image_size), '--passes', str(args.passes),
           '--device', args.device]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f'ERROR: measuring {subnet_path} failed.')
    # The child prints its result as the last line; anything before it is
    # library noise (warnings) and is ignored.
    return json.loads(proc.stdout.strip().splitlines()[-1])


def append_csv(path, rows):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def print_table(rows):
    def fmt(v):
        return f'{"-":>7}' if v is None else f'{v:7.1f}'
    print('\n  model  batch  weights  resident  peak_alloc  peak_reserved  '
          'context  sys_used_delta')
    for r in rows:
        print(f'  {r["model_id"]:>5}  {r["batch_size"]:>5}  {fmt(r["weights_mb"])}'
              f'  {fmt(r["resident_alloc_mb"])}   {fmt(r["peak_alloc_mb"])}'
              f'      {fmt(r["peak_reserved_mb"])}  {fmt(r["context_mb"])}'
              f'     {fmt(r["sys_used_delta_mb"])}')
    print('  (all MB)\n')


def parse_args():
    p = argparse.ArgumentParser(
        description='Measure memory use of the selected CompOFA subnets.')
    p.add_argument('-n', '--net', type=str, help='Path to the OFA checkpoint')
    p.add_argument('--model_id', type=int, choices=sorted(SELECTED_MODELS),
                   help='Measure one model only (default: all six)')
    p.add_argument('--batch-sizes', type=lambda s: [int(x) for x in s.split(',')],
                   default=[1, 16],
                   help='Comma-separated batch sizes (default: 1,16)')
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--passes', type=int, default=10,
                   help='Forward passes per batch size (default: 10)')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda',
                   help='cpu only for a dry run off the Jetson; GPU columns '
                        'are left empty')
    p.add_argument('-o', '--output', type=str,
                   default='data/jetson_memory.csv',
                   help='CSV to append results to')
    p.add_argument('--worker', type=str, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not args.worker and not args.net:
        p.error('-n/--net is required')
    return args


def main():
    args = parse_args()

    if args.worker:
        rows = measure_subnet(args.worker, args.batch_sizes, args.image_size,
                              args.passes, args.device)
        print(json.dumps(rows))
        return

    print('=' * 68)
    print('  JETSON MODEL MEMORY MEASUREMENT')
    print('=' * 68)
    env = collect_environment()
    print(f'  Device       : {env["device_model"]}')
    print(f'  Power mode   : {env["power_mode"]}')
    print(f'  Batch sizes  : {args.batch_sizes} at {args.image_size}px, '
          f'{args.passes} passes each, device={args.device}')

    model_ids = [args.model_id] if args.model_id else sorted(SELECTED_MODELS)
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = extract_subnets(args.net, model_ids, tmp)
        for mid in model_ids:
            print(f'  Measuring model #{mid} ({SELECTED_MODELS[mid][0]}) ...',
                  flush=True)
            for r in run_child(paths[mid], args):
                rows.append({'timestamp': stamp,
                             'device_model': env['device_model'],
                             'power_mode': env['power_mode'],
                             'model_id': mid,
                             'footprint': SELECTED_MODELS[mid][0],
                             'image_size': args.image_size,
                             'passes': args.passes, **r})

    print_table(rows)
    append_csv(args.output, rows)
    print(f'  Appended {len(rows)} rows to {args.output}')


if __name__ == '__main__':
    main()
