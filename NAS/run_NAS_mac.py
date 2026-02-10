# run_NAS_mac.py - Patched for Apple Silicon Multiprocessing

import os
import sys
import torch
import time
import math
import copy
import random
import argparse
import torch.nn as nn
import numpy as np
import pandas as pd
from torchvision import transforms, datasets
from matplotlib import pyplot as plt

# --- FIX 1: Robust Path Handling ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from ofa.model_zoo import ofa_net
from ofa.utils import download_url
from accuracy_predictor import AccuracyPredictor
from flops_table import FLOPsTable
from latency_table import LatencyTable
from evolution_finder import EvolutionFinder
from imagenet_eval_helper import evaluate_ofa_subnet
from ofa.imagenet_codebase.data_providers.imagenet import ImagenetDataProvider # Import this

# --- HELPER FUNCTION: Build Dataloader ---
def build_val_transform(size):
    return transforms.Compose([
        transforms.Resize(int(math.ceil(size / 0.875))),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--net', metavar='OFANET', help='OFA network', required=True)
    parser.add_argument('-t', '--target-hardware', metavar='TARGET_HARDWARE', help='Target Hardware', required=True)
    parser.add_argument('--imagenet-path', metavar='IMAGENET_PATH', type=str, required=True)

    args = parser.parse_args()
    
    # --- FIX 4: Set Global Default Path for RunManager ---
    ImagenetDataProvider.DEFAULT_PATH = args.imagenet_path
    # -----------------------------------------------------

    arch = {
        'compofa' : ('compofa', 'model_best_compofa_simple.pth.tar'),
        'compofa-elastic' : ('compofa-elastic', 'model_best_compofa_simple_elastic.pth.tar'),
        'ofa_mbv3_d234_e346_k357_w1.0' : ('ofa', 'ofa_mbv3_d234_e346_k357_w1.0'),
    }

    hardware_latency = {
        'note10' : [15, 20, 25, 30],
        'gpu' : [15, 25, 35, 45],
        'cpu' : [12, 15, 18, 21]
    }

    MODEL_DIR = os.path.join(parent_dir, 'ofa/checkpoints/%s' % (arch[args.net][1]))
    imagenet_data_path = args.imagenet_path 

    # Random Seed
    random_seed = 3
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    print('Successfully imported all packages and configured random seed to %d!'%random_seed)

    # --- FIX 2: Apple Silicon (MPS) Support ---
    if torch.backends.mps.is_available():
        device = 'mps'
        print('Using Apple Metal (MPS).')
    else:
        device = 'cpu'
        print('Using CPU (Warning: This will be slow).')

    # Initialize the OFA Network
    print(f"Loading model from {MODEL_DIR}...")
    ofa_network = ofa_net(args.net, model_dir=MODEL_DIR, pretrained=True)
    ofa_network = ofa_network.to(device)
    print('The OFA Network is ready.')

    # Initialize ImageNet Dataloader
    print('Initializing ImageNet Dataloader...')
    try:
        data_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(
                root=os.path.join(imagenet_data_path, 'val'),
                transform=build_val_transform(224)
            ),
            batch_size=64, 
            shuffle=True,
            num_workers=0,  # Set to 0 to avoid multiprocessing headaches during debug
            pin_memory=False, 
            drop_last=False,
        )
        print('The ImageNet dataloader is ready.')
    except Exception as e:
        print(f"Error loading ImageNet: {e}")
        sys.exit(1)

    # Accuracy Predictor
    accuracy_predictor = AccuracyPredictor(
        pretrained=True,
        device='cpu' 
    )
    print('The accuracy predictor is ready!')

    # Latency Table
    target_hardware = args.target_hardware
    use_latency_table = True if target_hardware == 'note10' else False
    latency_table = LatencyTable(device=target_hardware,
                                 use_latency_table=use_latency_table,
                                 network=args.net)

    # Hyper-parameters
    latency_constraint = hardware_latency[args.target_hardware][0]
    P = 100 
    N = 500  
    r = 0.25 
    params = {
        'constraint_type': target_hardware, 
        'efficiency_constraint': latency_constraint,
        'mutate_prob': 0.1, 
        'mutation_ratio': 0.5, 
        'efficiency_predictor': latency_table, 
        'accuracy_predictor': accuracy_predictor, 
        'population_size': P,
        'max_time_budget': N,
        'parent_ratio': r,
        'arch' : arch[args.net][0],
    }

    # Run NAS
    finder = EvolutionFinder(**params)
    result_lis = []

    for latency in hardware_latency[args.target_hardware]:
        print(f"\n--- Running NAS for Latency Constraint: {latency} ms ---")
        finder.set_efficiency_constraint(latency)
        best_valids, best_info = finder.run_evolution_search()
        result_lis.append(best_info)

    print("NAS Completed!")

    # Evaluate the searched model on ImageNet
    models = []
    
    # Import RunManager inside main to avoid circular dependencies
    from ofa.imagenet_codebase.run_manager import RunManager, ImagenetRunConfig

    for result in result_lis:
        _, net_config, latency = result
        print('Evaluating the sub-network with latency = %.1f ms on %s' % (latency, target_hardware))
        
        ofa_network.set_active_subnet(ks=net_config['ks'], d=net_config['d'], e=net_config['e'])
        
        # --- CRITICAL: Manually Calibrate BN here to avoid multiprocessing recursion in helper ---
        subnet = ofa_network.get_active_subnet(preserve_weight=True)
        subnet.to(device)
        
        # Create a temporary config just for this validation
        # We use init=False to avoid creating a new dataloader
        run_config = ImagenetRunConfig(test_batch_size=64, n_worker=0) # Worker 0 for safety
        
        # Force the path again just in case
        run_config.data_provider.path = imagenet_data_path

        run_manager = RunManager('.tmp/eval_subnet', subnet, run_config, init=False, no_gpu=(device=='cpu'))
        
        # Inject the existing dataloader so we don't spawn new workers incorrectly
        run_manager.test_loader = data_loader
        
        print("=> Calibrating BN...")
        run_manager.reset_running_statistics(net=subnet)
        
        print("=> Validating...")
        loss, top1, top5 = run_manager.validate(net=subnet)
            
        print(f"Result: Latency {latency}ms -> Top1 {top1:.2f}%")
        models.append([net_config, top1, latency])

    df = pd.DataFrame(models, columns=['Model', 'Accuracy', 'Latency'])
    df.to_csv('NAS_results.csv')
    print('NAS results saved to NAS_results.csv')

# --- FIX 3: THE MAIN GUARD ---
if __name__ == '__main__':
    main()