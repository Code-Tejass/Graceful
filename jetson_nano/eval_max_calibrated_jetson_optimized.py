import argparse
import os
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from tqdm import tqdm

# --- IMPORT 1: Enable Elastic Kernels Globally ---
from ofa.elastic_nn.modules.dynamic_op import DynamicSeparableConv2d
DynamicSeparableConv2d.KERNEL_TRANSFORM_MODE = 1

try:
    from ofa_mbv3 import OFAMobileNetV3
except ImportError:
    from ofa.elastic_nn.networks import OFAMobileNetV3

from ofa.imagenet_codebase.data_providers.imagenet import ImagenetDataProvider
from ofa.imagenet_codebase.run_manager import ImagenetRunConfig, RunManager
from ofa.utils import AverageMeter, accuracy

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--net', help='Path to checkpoint', required=True)
    parser.add_argument('--imagenet_path', help='Path to ImageNet', required=True)
    parser.add_argument('-b', '--batch-size', type=int, default=16)
    parser.add_argument('-j', '--workers', type=int, default=2)
    parser.add_argument('--fp16', action='store_true', help='Enable FP16 mixed precision')
    parser.add_argument('--image-size', type=int, default=224, choices=[128, 160, 192, 224])
    parser.add_argument('--bn-batch-size', type=int, default=50, help='Batch size for BN calibration')
    args = parser.parse_args()
    
    if torch.cuda.is_available():
        args.device = 'cuda'
        cudnn.benchmark = True
        print("=> Using NVIDIA CUDA (Jetson Nano Optimized)")
    else:
        args.device = 'cpu'
        print("=> Using CPU")
        
    ImagenetDataProvider.DEFAULT_PATH = args.imagenet_path
    return args

def print_gpu_memory(prefix=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        max_allocated = torch.cuda.max_memory_allocated() / 1024**2
        print(f"{prefix} GPU Memory: {allocated:.1f}MB (Max: {max_allocated:.1f}MB)")

def get_jetson_info():
    info = {}
    try:
        with open('/sys/devices/system/cpu/cpufreq/policy0/scaling_governor', 'r') as f:
            info['governor'] = f.read().strip()
    except:
        info['governor'] = "unknown"
    return info

def validate_optimized(run_manager, net, args):
    net.eval()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    data_loader = run_manager.run_config.test_loader
    
    # Warm-up (10 batches)
    print("=> Warming up (10 batches)...")
    with torch.no_grad():
        for i, (images, labels) in enumerate(data_loader):
            if i >= 10: break
            images, labels = images.to(args.device), labels.to(args.device)
            if args.fp16:
                with torch.cuda.amp.autocast():
                    net(images)
            else:
                net(images)
    
    # Timing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    print("=> Starting timed validation...")
    start_time = time.time()
    start_event.record()
    
    total_images = 0
    with torch.no_grad():
        with tqdm(total=len(data_loader), desc='Validate') as t:
            for i, (images, labels) in enumerate(data_loader):
                images, labels = images.to(args.device), labels.to(args.device)
                
                # Forward pass
                if args.fp16:
                    with torch.cuda.amp.autocast():
                        output = net(images)
                else:
                    output = net(images)
                
                loss = nn.CrossEntropyLoss()(output, labels)
                
                # Metrics
                acc1, acc5 = accuracy(output, labels, topk=(1, 5))
                losses.update(loss.item(), images.size(0))
                top1.update(acc1[0].item(), images.size(0))
                top5.update(acc5[0].item(), images.size(0))
                total_images += images.size(0)
                
                t.set_postfix({
                    'loss': losses.avg,
                    'top1': top1.avg,
                    'top5': top5.avg,
                    'img_size': images.size(2),
                })
                t.update(1)
                
    end_event.record()
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    total_time_s = total_time_ms / 1000.0
    throughput = total_images / total_time_s
    latency = total_time_ms / total_images
    
    return losses.avg, top1.avg, top5.avg, total_time_s, throughput, latency

if __name__ == '__main__':
    args = parse_args()
    jetson_info = get_jetson_info()
    print(f"=> Jetson Governor: {jetson_info['governor']}")
    print_gpu_memory("Initial")

    # 1. Initialize Network
    net = OFAMobileNetV3(
            n_classes=1000, dropout_rate=0, width_mult_list=1.0, 
            ks_list=[3, 5, 7], expand_ratio_list=[3, 4, 6], depth_list=[2, 3, 4],
            compound=True, fixed_kernel=False
    )

    # 2. Load Weights
    print(f"=> Loading weights from {args.net}...")
    checkpoint = torch.load(args.net, map_location='cpu')
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    net.load_weights_from_net(state_dict)

    # 3. Set Active Subnet (MAX)
    print(f"=> Setting Active Subnet to MAX (ks=7, e=6, d=4), Image Size={args.image_size}")
    net.set_active_subnet(ks=7, e=6, d=4)
    net.to(args.device)
    print_gpu_memory("After model .to()")

    # 4. Setup Run Manager
    run_config = ImagenetRunConfig(test_batch_size=args.batch_size, n_worker=args.workers)
    run_manager = RunManager('.tmp/eval_subnet', net, run_config, init=False, no_gpu=(args.device == 'cpu'))
    run_config.data_provider.assign_active_img_size(args.image_size)

    # 5. BN Calibration
    print(f"=> Calibrating BN statistics (Batch Size={args.bn_batch_size})...")
    # Custom calibration to handle FP16 and memory cleanup
    from ofa.elastic_nn.utils import set_running_statistics
    subnet = net.get_active_subnet(preserve_weight=True)
    subnet.to(args.device)
    
    sub_train_loader = run_manager.run_config.random_sub_train_loader(2000, args.bn_batch_size)
    
    if args.fp16:
        # We wrap set_running_statistics logic or just call it if we don't care about internal FP16
        # set_running_statistics does its own forward passes.
        with torch.cuda.amp.autocast():
            set_running_statistics(subnet, sub_train_loader)
    else:
        set_running_statistics(subnet, sub_train_loader)
        
    print_gpu_memory("After calibration")
    torch.cuda.empty_cache()
    print_gpu_memory("After empty_cache")

    # 6. Validate
    loss, top1, top5, t_time, thput, lat = validate_optimized(run_manager, subnet, args)
    
    print("\n" + "="*30)
    print("      FINAL RESULTS")
    print("="*30)
    print(f"Top-1 Accuracy:  {top1:.3f}%")
    print(f"Top-5 Accuracy:  {top5:.3f}%")
    print(f"Total Time:      {t_time:.2f} s")
    print(f"Throughput:      {thput:.2f} images/s")
    print(f"Avg Latency:     {lat:.2f} ms/image")
    print(f"Config:          FP16={args.fp16}, BS={args.batch_size}, Res={args.image_size}")
    print_gpu_memory("Final")
    print("="*30)
