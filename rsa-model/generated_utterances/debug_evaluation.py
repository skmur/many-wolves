import numpy as np
import sys
import os

# Add the current directory to Python path and import functions directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the functions without the argument parser
import json
import pickle
import pandas as pd
import arviz
from scipy.special import softmax
from scipy.stats import entropy
from cmdstanpy import CmdStanModel

# Debug script to identify NaN issues
def debug_evaluation():
    # Load data
    print("Loading data...")
    try:
        data = load_expanded_data('llama-instruct', 'app')
        print(f"✓ Data loaded: {len(data['utterances'])} utterances, {len(data['states'])} states")

        # Check for NaN/inf in input data
        print("\n=== Data Quality Check ===")
        print(f"P_L0 shape: {data['P_L0'].shape}")
        print(f"P_L0 has NaN: {np.isnan(data['P_L0']).any()}")
        print(f"P_L0 has inf: {np.isinf(data['P_L0']).any()}")
        print(f"P_L0 min: {np.min(data['P_L0'])}, max: {np.max(data['P_L0'])}")

        print(f"V_L0 shape: {data['V_L0'].shape}")
        print(f"V_L0 has NaN: {np.isnan(data['V_L0']).any()}")
        print(f"V_L0 has inf: {np.isinf(data['V_L0']).any()}")
        print(f"V_L0 min: {np.min(data['V_L0'])}, max: {np.max(data['V_L0'])}")

        # Check ground truth data
        print(f"\n=== Ground Truth Check ===")
        for state in ['1', '2']:  # Just check first 2 states
            gt_data = data['utt_dists'][state]
            gt_values = list(gt_data.values())
            print(f"State {state}: sum={sum(gt_values):.6f}, min={min(gt_values):.6e}, max={max(gt_values):.6f}")
            if sum(gt_values) == 0:
                print(f"  ⚠️  State {state} has all zero probabilities!")

    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return

    # Load MAP estimates
    print("\n=== Loading MAP estimates ===")
    try:
        map_params = load_map_estimates('llama-instruct', 'first')
        print(f"✓ MAP params loaded:")
        print(f"  Alpha: {map_params['alpha']}")
        print(f"  Phi: {map_params['phi']}")
        print(f"  Weights: {map_params['weights']}")

        # Check for valid parameters
        if map_params['alpha'] <= 0:
            print("  ⚠️  Alpha is <= 0")
        if not (0 <= map_params['phi'] <= 1):
            print("  ⚠️  Phi is outside [0,1]")
        if abs(sum(map_params['weights']) - 1.0) > 1e-6:
            print(f"  ⚠️  Weights don't sum to 1: {sum(map_params['weights'])}")

    except Exception as e:
        print(f"✗ Error loading MAP estimates: {e}")
        return

    # Test a simple forward pass and examine intermediate values
    print("\n=== Testing Forward Pass ===")
    try:
        # Create a minimal test case
        test_data = {
            'n_state': 2,
            'utterances': data['utterances'][:3],  # Just 3 utterances
            'states': ['1', '2'],
            'P_L0': data['P_L0'][:3, :2],  # 3 utterances, 2 states
            'V_L0': data['V_L0'][:3],      # 3 utterances
            'utt_dists': {
                '1': {utt: data['utt_dists']['1'][utt] for utt in data['utterances'][:3]},
                '2': {utt: data['utt_dists']['2'][utt] for utt in data['utterances'][:3]}
            }
        }

        print(f"Testing with {len(test_data['utterances'])} utterances")

        # Check that probabilities are normalized
        for i, utt in enumerate(test_data['utterances']):
            prob_sum = np.sum(test_data['P_L0'][i, :])
            print(f"  {utt[:30]}... P_L0 sum: {prob_sum:.6f}")

        result = run_forward_pass_stan(test_data, map_params, verbose=True)

        if result:
            print("✓ Forward pass completed")
            print(f"KL divergences: {result['kl_divergences']}")

            # Examine predictions
            for state in test_data['states']:
                pred = result['predictions'][state]
                pred_values = list(pred.values())
                print(f"State {state} predictions: sum={sum(pred_values):.6f}, min={min(pred_values):.6e}")

        else:
            print("✗ Forward pass failed")

    except Exception as e:
        print(f"✗ Error in forward pass: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_evaluation()