import argparse
import os
import torch
import torch.nn as nn
import torch.backends.mps

# --- IMPORT 1: Enable Elastic Kernels Globally ---
# Even though we run in "Fixed" mode, we need this to prevent loading errors
from ofa.elastic_nn.modules.dynamic_op import DynamicSeparableConv2d
DynamicSeparableConv2d.KERNEL_TRANSFORM_MODE = 1

try:
    from ofa_mbv3 import OFAMobileNetV3
except ImportError:
    from ofa.elastic_nn.networks import OFAMobileNetV3

from ofa.imagenet_codebase.data_providers.imagenet import ImagenetDataProvider
from ofa.imagenet_codebase.run_manager import ImagenetRunConfig, RunManager

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--net', help='Path to checkpoint', required=True)
    parser.add_argument('--imagenet_path', help='Path to ImageNet', required=True)
    parser.add_argument('-b', '--batch-size', type=int, default=64) # Safe for Mac
    parser.add_argument('-j', '--workers', type=int, default=4)
    args = parser.parse_args()
    
    if torch.backends.mps.is_available():
        args.device = 'mps'
        print("=> Using Apple Metal Performance Shaders (MPS)")
    else:
        args.device = 'cpu'
        print("=> Using CPU")
        
    ImagenetDataProvider.DEFAULT_PATH = args.imagenet_path
    return args

if __name__ == '__main__':
    args = parse_args()

    # 1. Initialize Network (Fixed Kernel Mode)
    # We use fixed_kernel=True to match your setup
    print("=> Initializing OFAMobileNetV3 (Fixed Kernel Mode)...")
    net = OFAMobileNetV3(
            n_classes=1000, 
            dropout_rate=0, 
            width_mult_list=1.0, 
            ks_list=[3, 5, 7], 
            expand_ratio_list=[3, 4, 6], 
            depth_list=[2, 3, 4],
            compound=True, 
            fixed_kernel=True
    )

    # 2. Load Weights
    print(f"=> Loading weights from {args.net}...")
    checkpoint = torch.load(args.net, map_location='cpu')
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    net.load_weights_from_net(state_dict)

    # --- CRITICAL FIX: FORCE MAX SUBNET HERE ---
    # We do this BEFORE RunManager so the FLOPs count is correct.
    # ks=None (keep fixed kernels), e=6 (max expansion), d=4 (max depth)
    '''print("=> Setting Active Subnet to MAX (Depth=4, Expand=6)...")
    net.set_active_subnet(ks=5, e=4, d=3)'''
    
    # Move to Mac GPU
    net.to(torch.device(args.device))

    # 3. Setup Run Manager
    # Now RunManager will see the full model and should report ~219M FLOPs
    run_config = ImagenetRunConfig(test_batch_size=args.batch_size, n_worker=args.workers)
    run_manager = RunManager('.tmp/eval_subnet', net, run_config, init=False, no_gpu=(args.device == 'cpu'))
    run_config.data_provider.assign_active_img_size(224)

    # 4. Validate
    #print("=> Validating Max Subnet...")
    
    print("=> Sampling a RANDOM Subnet...")
    net.sample_active_subnet()

    print(f"Current Depth:  {net.runtime_depth}")
    current_width = []
    for block in net.blocks:
        # Check if the block has an adjustable width
        if hasattr(block.mobile_inverted_conv, 'active_expand_ratio'):
            current_width.append(block.mobile_inverted_conv.active_expand_ratio)
        else:
            # If it's a fixed block (like the first one), just record its static expansion
            # Usually 1 for the first block
            current_width.append(1)
            
    print(f"Current Width: {current_width}")
    # We use get_active_subnet() instead of sample_active_subnet()
    # This keeps the MAX settings we forced above.
    subnet = net.get_active_subnet(preserve_weight=True)
    subnet.to(torch.device(args.device))

    # --- CRITICAL FIX: CALIBRATE BATCH NORM ---
    # This runs ~2000 training images through the subnet to fix the 
    # Mean/Variance. Without this, accuracy is 0.1%.
    print("=> Calibrating BN statistics (this takes a minute)...")
    run_manager.reset_running_statistics(net=subnet)
    # ------------------------------------------
    
    loss, top1, top5 = run_manager.validate(net=subnet)
    print(f"\nFinal Results -- Top-1: {top1:.3f} | Top-5: {top5:.3f}")