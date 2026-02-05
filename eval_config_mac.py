import os
import torch
import argparse
from ofa.elastic_nn.networks import OFAMobileNetV3
from ofa.imagenet_codebase.data_providers.imagenet import ImagenetDataProvider
from ofa.imagenet_codebase.run_manager import ImagenetRunConfig, RunManager

def setup_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        # Optimization for M4: Fallback to CPU if an op isn't supported on Metal
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    else:
        device = torch.device("cpu")
    print(f"--- Running on M4 GPU (Device: {device}) ---")
    return device

def evaluate_compofa():
    parser = argparse.ArgumentParser()
    parser.add_argument('--net_path', type=str, required=True, help='Path to supernet checkpoint')
    parser.add_argument('--imagenet_path', type=str, required=True, help='Path to ImageNet val set')
    parser.add_argument('--batch_size', type=int, default=128) # Start lower for M4 stability
    args = parser.parse_args()

    device = setup_device()
    ImagenetDataProvider.DEFAULT_PATH = args.imagenet_path

    # 1. Load the CompOFA Supernet
    net = OFAMobileNetV3(
        n_classes=1000, dropout_rate=0, width_mult_list=1.0, 
        ks_list=[3, 5, 7], expand_ratio_list=[3, 4, 6], depth_list=[2, 3, 4],
        compound=True, fixed_kernel=True
    )
    
    checkpoint = torch.load(args.net_path, map_location='cpu')
    net.load_weights_from_net(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    net.to(device)

    # 2. Configure Validation
    run_config = ImagenetRunConfig(test_batch_size=args.batch_size, n_worker=8)
    run_manager = RunManager('.tmp/eval_m4', net, run_config, init=False)
    run_config.data_provider.assign_active_img_size(224)

    # 3. Evaluate the 3 standard CompOFA subnets (Small, Medium, Large)
    configs = [
        {'name': 'Small',  'd': 2, 'e': 3}, 
        {'name': 'Medium', 'd': 3, 'e': 4},
        {'name': 'Large',  'd': 4, 'e': 6},
    ]

    print(f"{'Config (D, E)':<15} | {'Top-1 Accuracy':<15}")
    print("-" * 35)

    for cfg in configs:
        # Notice: No 'ks' parameter here! 
        # The network already knows which kernels to use because it is "Fixed"
        net.set_active_subnet(d=cfg['d'], e=cfg['e']) 
    
        subnet = net.get_active_subnet(preserve_weight=True)
    
        run_manager.reset_running_statistics(net=subnet)
        _, top1, _ = run_manager.validate(net=subnet)
    
        print(f"{cfg['name']} Model (D={cfg['d']}, E={cfg['e']}) | Top-1: {top1:.2f}%")

if __name__ == '__main__':
    evaluate_compofa()