import argparse
import os
import random
import torch

from ofa.imagenet_classification.data_providers.imagenet import ImagenetDataProvider
from ofa.imagenet_classification.elastic_nn.networks import OFAMobileNetV3
from ofa.imagenet_classification.run_manager import RunManager


# -----------------------------
# Device selection (CUDA / MPS / CPU)
# -----------------------------
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


# -----------------------------
# Argument parsing
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--net',
        type=str,
        required=True,
        help='Path to pretrained CompOFA checkpoint'
    )
    parser.add_argument(
        '--imagenet_path',
        type=str,
        required=True,
        help='Path to ImageNet dataset'
    )
    parser.add_argument(
        '-j',
        '--workers',
        type=int,
        default=8,
        help='Data loading workers (lower for macOS)'
    )
    parser.add_argument(
        '-b',
        '--batch-size',
        type=int,
        default=64,
        help='Batch size'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed'
    )

    args = parser.parse_args()

    # device
    args.device = get_device()

    # ImageNet path
    ImagenetDataProvider.DEFAULT_PATH = args.imagenet_path

    # multi-GPU batch scaling (CUDA only)
    if args.device.type == "cuda" and torch.cuda.device_count() > 1:
        args.batch_size *= torch.cuda.device_count()

    return args


# -----------------------------
# Main
# -----------------------------
def main():
    args = parse_args()

    print(f"Running on device: {args.device}")

    # reproducibility
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # -----------------------------
    # Build network
    # -----------------------------
    net = OFAMobileNetV3(
        n_classes=1000,
        dropout_rate=0,
        width_mult_list=1.0,
        ks_list=[3, 5, 7],
        expand_ratio_list=[3, 4, 6],
        depth_list=[2, 3, 4]
    )

    # load pretrained weights
    checkpoint = torch.load(args.net, map_location="cpu")
    net.load_weights_from_net(checkpoint["state_dict"])

    net = net.to(args.device)

    # -----------------------------
    # Run manager
    # -----------------------------
    run_manager = RunManager(
        '.',
        net,
        init=False,
        run_config={
            'train_batch_size': args.batch_size,
            'test_batch_size': args.batch_size,
            'valid_batch_size': args.batch_size,
            'n_worker': args.workers,
            'dataset': 'imagenet'
        }
    )

    # -----------------------------
    # Sample a random compound subnet
    # -----------------------------
    best = 0
for i in range(20):
    net.sample_active_subnet()
    subnet = net.get_active_subnet(preserve_weight=True).to(args.device)
    run_manager.reset_running_statistics(net=subnet)
    _, top1, _ = run_manager.validate(net=subnet)
    best = max(best, top1)
    print(f"Run {i}: Top-1 = {top1:.2f}")

    print("Best Top-1:", best)
    loss, top1, top5 = run_manager.validate(net=subnet)

    print('----------------------------------------')
    print(f'Validation results:')
    print(f'  Top-1 Acc: {top1:.3f}')
    print(f'  Top-5 Acc: {top5:.3f}')
    print('----------------------------------------')


if __name__ == '__main__':
    main()
