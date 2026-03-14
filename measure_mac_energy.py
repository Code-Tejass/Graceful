import time
import torch
import argparse
import os
import sys

# --- 1. Setup Environment ---
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Fix for Elastic Kernels
from ofa.elastic_nn.modules.dynamic_op import DynamicSeparableConv2d
DynamicSeparableConv2d.KERNEL_TRANSFORM_MODE = 1

from ofa.model_zoo import ofa_net

def measure_inference_loop(net, resolution, duration=30):
    """Runs the model continuously for `duration` seconds with specific resolution."""
    
    # --- CRITICAL: Create Dummy Input with Correct Resolution ---
    # Your NAS results specify different resolutions (160 vs 192)
    dummy_input = torch.randn(1, 3, resolution, resolution).to('mps') 
    
    print(f"=> Warming up GPU (Resolution: {resolution}x{resolution})...")
    start_warm = time.time()
    while time.time() - start_warm < 5:
        _ = net(dummy_input)
        
    print(f"\n[STATUS] RUNNING! Check your Power Terminal now! (Duration: {duration}s)")
    print("-" * 60)
    
    count = 0
    start_run = time.time()
    while time.time() - start_run < duration:
        _ = net(dummy_input)
        count += 1
        
    end_run = time.time()
    avg_latency = (end_run - start_run) / count * 1000
    
    print("-" * 60)
    print(f"[RESULT] Finished.")
    print(f"Total Images: {count}")
    print(f"Average Latency: {avg_latency:.2f} ms")
    return avg_latency

if __name__ == '__main__':
    # --- 2. Load the Supernet ---
    print("=> Loading Supernet on Apple M-Series GPU (MPS)...")
    model_path = 'ofa/checkpoints/model_best_compofa_simple.pth.tar' 
    
    net = ofa_net('compofa', model_dir=model_path, pretrained=True)
    net.to('mps')
    net.eval()

    # --- 3. YOUR SPECIFIC NAS RESULTS ---
    # I have cleaned the np.int64 wrappers so it runs in pure Python
    subnets = {
        "NAS_Result_15ms": {
            'ks': [3, 3, 3, 3, 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 5],
            'e':  [3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4],
            'd':  [2, 3, 2, 3, 3],
            'r':  160  # Resolution 160
        },
        "NAS_Result_20ms": {
            'ks': [3, 3, 3, 3, 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 5],
            'e':  [3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4],
            'd':  [2, 3, 2, 3, 3],
            'r':  192  # Resolution 192
        }
    }

    # --- 4. Run the Test ---
    print(f"=> Ready to test {len(subnets)} subnets.")
    
    for name, config in subnets.items():
        print(f"\n\n>>> PREPARING SUBNET: {name} (Res: {config['r']}) <<<")
        
        # Apply the architecture
        net.set_active_subnet(ks=config['ks'], e=config['e'], d=config['d'])
        subnet = net.get_active_subnet(preserve_weight=True)
        subnet.to('mps')
        
        # Run loop with the SPECIFIC resolution found by NAS
        latency = measure_inference_loop(subnet, resolution=config['r'], duration=20)
        
        # Cool-down
        print("=> Cooling down for 10s (Watch power drop)...")
        time.sleep(10)