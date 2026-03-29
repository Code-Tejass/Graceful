import argparse
import csv
import os
import threading
import time
import torch

from ofa.elastic_nn.modules.dynamic_op import DynamicSeparableConv2d
DynamicSeparableConv2d.KERNEL_TRANSFORM_MODE = 1

try:
    from ofa_mbv3 import OFAMobileNetV3
except ImportError:
    from ofa.elastic_nn.networks import OFAMobileNetV3

from ofa.imagenet_codebase.data_providers.imagenet import ImagenetDataProvider
from ofa.imagenet_codebase.run_manager import ImagenetRunConfig, RunManager

# ─── EASILY EDITABLE: add/remove/modify models here ───────────────────────────
# Compound rule: stage depth → per-block expansion ratio
WIDTH_MAP = {2: 3, 3: 4, 4: 6}
BLOCKS_PER_STAGE = 4  # MBv3 has 4 blocks per stage, 5 stages

SELECTED_MODELS = [
    {"id":  2, "footprint": "D=11 W=36",  "d": [2, 2, 2, 2, 3]},
    {"id":  6, "footprint": "D=13 W=54",  "d": [2, 2, 2, 3, 4]},
    {"id":  8, "footprint": "D=14 W=60",  "d": [2, 2, 3, 3, 4]},
    {"id": 12, "footprint": "D=15 W=72",  "d": [2, 2, 3, 4, 4]},
    {"id": 17, "footprint": "D=17 W=90",  "d": [2, 3, 4, 4, 4]},
    {"id": 20, "footprint": "D=19 W=108", "d": [3, 4, 4, 4, 4]},
]
# ──────────────────────────────────────────────────────────────────────────────


# ─── JETSON NANO POWER SENSOR PATHS ──────────────────────────────────────────
# The INA3221 chip monitors 3 power rails. VDD_IN (channel 1) is the total
# board input power — it captures GPU + CPU + memory, exactly what we want.
#
# Older Jetson Nano (JetPack 4.x): pre-computed power file via ina3221x driver
# Newer Jetson Orin (JetPack 6 / R36): hwmon interface, must compute V * I
#
# Sensor entries are (voltage_path, current_path) for hwmon boards,
# or (power_path, None) for older boards where power is pre-computed.
POWER_SENSOR_PATHS = [
    # Jetson Orin — JetPack 6 (R36): VDD_IN = hwmon1 channel 1
    ('/sys/class/hwmon/hwmon1/in1_input', '/sys/class/hwmon/hwmon1/curr1_input'),
    # Jetson Nano B01 (4GB) — JetPack 4.x
    ('/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0/in_power0_input', None),
    # Jetson Nano A02 — JetPack 4.x
    ('/sys/bus/i2c/drivers/ina3221x/1-0040/iio:device0/in_power0_input', None),
    # Some other board revisions
    ('/sys/bus/i2c/drivers/ina3221x/7-0040/iio:device0/in_power0_input', None),
]


def find_power_sensor():
    """Find the first available power sensor on this Jetson board.

    Returns a (voltage_path, current_path) tuple. If current_path is None,
    the voltage_path already contains pre-computed power in mW.
    Returns None if no sensor is found.
    """
    import os
    for v_path, i_path in POWER_SENSOR_PATHS:
        if os.path.exists(v_path):
            return (v_path, i_path)
    return None


def read_power_mw(sensor):
    """Read instantaneous power in milliwatts from the Jetson power sensor.

    sensor: (voltage_path, current_path) tuple from find_power_sensor().
    - If current_path is None: voltage_path holds pre-computed mW directly.
    - Otherwise: power = voltage_mV * current_mA / 1000
    """
    v_path, i_path = sensor
    try:
        if i_path is None:
            with open(v_path, 'r') as f:
                return float(f.read().strip())
        else:
            with open(v_path, 'r') as f:
                voltage_mv = float(f.read().strip())
            with open(i_path, 'r') as f:
                current_ma = float(f.read().strip())
            return voltage_mv * current_ma / 1000.0
    except Exception:
        return 0.0


class PowerMonitor:
    """
    Background thread that samples the Jetson power sensor every 100ms.

    Usage:
        monitor = PowerMonitor(sensor_path)
        monitor.start()
        ... do work ...
        energy_j = monitor.stop()   # returns total energy in Joules

    Energy formula:
        Energy (J) = sum(power_mW * sample_interval_s) / 1000
        e.g. 4500 mW * 0.1 s * 600 samples / 1000 = 270 J
    """

    SAMPLE_INTERVAL = 0.1  # seconds between samples (100ms)

    def __init__(self, sensor_path):
        self.sensor_path = sensor_path
        self._samples = []       # list of (power_mw, timestamp) collected during run
        self._running = False
        self._thread = None

    def start(self):
        """Start sampling power in the background."""
        self._samples = []
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def _sample_loop(self):
        """Internal loop: read power sensor every 100ms until stop() is called."""
        while self._running:
            power_mw = read_power_mw(self.sensor_path)
            self._samples.append(power_mw)
            time.sleep(self.SAMPLE_INTERVAL)

    def stop(self):
        """
        Stop sampling and return total energy consumed in Joules.
        Energy = sum of (each sample in mW * 0.1s interval) / 1000 to convert mW→W
        """
        self._running = False
        self._thread.join()

        # Integrate power over time: each sample represents 100ms of consumption
        energy_j = sum(self._samples) * self.SAMPLE_INTERVAL / 1000.0
        return round(energy_j, 3)


# ──────────────────────────────────────────────────────────────────────────────


def build_expand_list(depth_per_stage):
    """Build per-block expansion ratio list from per-stage depths using WIDTH_MAP."""
    e_list = []
    for d in depth_per_stage:
        e_list.extend([WIDTH_MAP[d]] * BLOCKS_PER_STAGE)
    return e_list


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate selected CompOFA subnets on Jetson')
    parser.add_argument('-n', '--net', help='Path to OFA checkpoint', required=True)
    parser.add_argument('--imagenet_path', help='Path to ImageNet dataset', required=True)
    parser.add_argument('-b', '--batch-size', type=int, default=16)  # Safe for Jetson Nano 4GB
    parser.add_argument('-j', '--workers', type=int, default=2)       # ARM CPU is slower
    parser.add_argument('--model_id', type=int, default=None,
                        help='Run only this model ID (2/6/8/12/17/20). Omit to run all.')
    parser.add_argument('--runs', type=int, default=5,
                        help='Number of validation runs per model (results are averaged)')
    parser.add_argument('--output_csv', default='results_selected_models.csv',
                        help='Path to save results CSV')
    args = parser.parse_args()

    if torch.cuda.is_available():
        args.device = 'cuda'
        print("=> Using NVIDIA CUDA (Jetson Nano)")
    else:
        args.device = 'cpu'
        print("=> Using CPU")

    ImagenetDataProvider.DEFAULT_PATH = args.imagenet_path
    return args



if __name__ == '__main__':
    args = parse_args()

    # Detect Jetson power sensor — if not found, energy columns will be 'N/A'
    # (allows the script to run on non-Jetson machines too, e.g. for debugging)
    sensor_path = find_power_sensor()
    if sensor_path:
        print(f"=> Power sensor found: {sensor_path[0]}")
    else:
        print("=> WARNING: No Jetson power sensor found — energy will not be measured.")

    # 1. Initialize network
    print("=> Initializing OFAMobileNetV3 (Compound Mode)...")
    net = OFAMobileNetV3(
        n_classes=1000,
        dropout_rate=0,
        width_mult_list=1.0,
        ks_list=[3, 5, 7],
        expand_ratio_list=[3, 4, 6],
        depth_list=[2, 3, 4],
        compound=True,
        fixed_kernel=False,
    )

    # 2. Load weights (once, reused for all models)
    print(f"=> Loading weights from {args.net}...")
    checkpoint = torch.load(args.net, map_location='cpu')
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    net.load_weights_from_net(state_dict)
    net.to(torch.device(args.device))

    # 3. Create RunManager once (used for data loading & validation across all models)
    run_config = ImagenetRunConfig(test_batch_size=args.batch_size, n_worker=args.workers)
    run_manager = RunManager('.tmp/eval_selected', net, run_config, init=False,
                             no_gpu=(args.device == 'cpu'))
    run_config.data_provider.assign_active_img_size(224)

    # 4. Evaluate each selected model
    models_to_run = SELECTED_MODELS
    if args.model_id is not None:
        models_to_run = [m for m in SELECTED_MODELS if m['id'] == args.model_id]
        if not models_to_run:
            valid_ids = [m['id'] for m in SELECTED_MODELS]
            raise ValueError(f"model_id {args.model_id} not found. Valid IDs: {valid_ids}")

    results = []
    for model in models_to_run:
        model_id = model['id']
        footprint = model['footprint']
        d = model['d']
        e = build_expand_list(d)

        print(f"\n{'='*60}")
        print(f"=> Model #{model_id} | {footprint} | depth={d}")
        print(f"   expand_ratios={e}")

        # Set subnet config → extract fixed subnet → calibrate BN once → validate N times
        net.set_active_subnet(ks=7, e=e, d=d)
        subnet = net.get_active_subnet(preserve_weight=True)
        subnet.to(torch.device(args.device))

        # ── BN CALIBRATION ────────────────────────────────────────────────────
        # BN calibration runs ~2000 training images through the subnet to fix
        # the batch norm mean/variance. This is a one-time setup cost per model,
        # NOT inference — so we measure its energy separately.
        print(f"=> Calibrating BN statistics for Model #{model_id}...")
        if sensor_path:
            bn_monitor = PowerMonitor(sensor_path)
            bn_monitor.start()

        run_manager.reset_running_statistics(net=subnet)

        if sensor_path:
            bn_energy_j = bn_monitor.stop()
            print(f"   BN calibration energy: {bn_energy_j} J")
        else:
            bn_energy_j = 'N/A'
        # ──────────────────────────────────────────────────────────────────────

        # ── VALIDATION RUNS ───────────────────────────────────────────────────
        # Each run passes the full validation set through the fixed subnet.
        # We measure energy separately per run so you can see:
        #   - consistency across runs (thermal throttling effects)
        #   - how much energy this model costs per full inference pass
        top1_runs, top5_runs, energy_runs, duration_runs = [], [], [], []
        for run in range(1, args.runs + 1):
            # Start power monitoring just before inference begins
            if sensor_path:
                val_monitor = PowerMonitor(sensor_path)
                val_monitor.start()

            t_start = time.time()
            loss, top1, top5 = run_manager.validate(net=subnet)
            run_duration_s = round(time.time() - t_start, 3)

            # Stop monitoring and collect total energy for this run
            if sensor_path:
                run_energy_j = val_monitor.stop()
                run_power_w = round(run_energy_j / run_duration_s, 3) if run_duration_s > 0 else 'N/A'
                print(f"   Run {run}/{args.runs} — Top-1: {top1:.3f} | Top-5: {top5:.3f} | Energy: {run_energy_j} J | Duration: {run_duration_s} s | Power: {run_power_w} W")
            else:
                run_energy_j = 'N/A'
                print(f"   Run {run}/{args.runs} — Top-1: {top1:.3f} | Top-5: {top5:.3f} | Duration: {run_duration_s} s")

            top1_runs.append(top1)
            top5_runs.append(top5)
            energy_runs.append(run_energy_j)
            duration_runs.append(run_duration_s)
        # ──────────────────────────────────────────────────────────────────────

        avg_top1 = sum(top1_runs) / len(top1_runs)
        avg_top5 = sum(top5_runs) / len(top5_runs)
        print(f"=> Model #{model_id} avg — Top-1: {avg_top1:.3f} | Top-5: {avg_top5:.3f}")

        row = {
            'model_id': model_id,
            'footprint': footprint,
            'depth': str(d),
            # Energy for BN calibration (setup cost, separate from inference)
            'bn_calibration_energy_j': bn_energy_j,
        }
        # Per-run accuracy, energy, and duration — one column per run
        for i, (t1, t5, ej, ds) in enumerate(zip(top1_runs, top5_runs, energy_runs, duration_runs), start=1):
            row[f'top1_run{i}'] = round(t1, 3)
            row[f'top5_run{i}'] = round(t5, 3)
            row[f'energy_run{i}_j'] = ej   # total Joules consumed during this validation run
            row[f'duration_run{i}_s'] = ds  # wall-clock time for this validation run
        row['avg_top1'] = round(avg_top1, 3)
        row['avg_top5'] = round(avg_top5, 3)
        results.append(row)

    # 5. Print summary table
    print(f"\n{'='*60}")
    print(f"SUMMARY — {len(results)} models, {args.runs} runs each (averaged)")
    print(f"{'='*60}")
    print(f"{'Model':<8} {'Footprint':<14} {'Depth':<22} {'Avg Top-1':>10} {'Avg Top-5':>10}")
    print(f"{'-'*60}")
    for r in results:
        print(f"#{r['model_id']:<7} {r['footprint']:<14} {r['depth']:<22} {r['avg_top1']:>10.3f} {r['avg_top5']:>10.3f}")

    # 6. Save results to CSV
    # Columns: model info | bn energy | per-run accuracy + energy | averages
    per_run_cols = []
    for i in range(1, args.runs + 1):
        per_run_cols += [f'top1_run{i}', f'top5_run{i}', f'energy_run{i}_j', f'duration_run{i}_s']
    fieldnames = ['model_id', 'footprint', 'depth', 'bn_calibration_energy_j'] + per_run_cols + ['avg_top1', 'avg_top5']
    # Append to existing CSV if it exists, otherwise create with header
    file_exists = os.path.isfile(args.output_csv)
    with open(args.output_csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)
    print(f"\n=> Results saved to {args.output_csv}")
