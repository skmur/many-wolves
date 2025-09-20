import numpy as np
import json
import os
from cmdstanpy import CmdStanModel

def normalize(scores):
    total = np.sum(scores)
    if total == 0:
        return np.ones_like(scores) / len(scores)
    return np.array(scores) / total

def load_expanded_data_debug(model_name, scenario):
    """Debug version of load_expanded_data"""

    # Load politeness (utterance choice) data
    politeness_path = f'../../llm-output/politeness/hf-expanded/politeness-{model_name}-mc-5stars.json'

    print(f"Loading politeness data from: {politeness_path}")
    if not os.path.exists(politeness_path):
        print(f"ERROR: File not found: {politeness_path}")
        return None

    with open(politeness_path, 'r') as f:
        politeness_data = json.load(f)

    # Load literal semantics data
    literal_path = f'../../llm-output/literal_semantics/hf-expanded/literal_semantics-{model_name}-mc-5stars.json'

    print(f"Loading literal semantics from: {literal_path}")
    if not os.path.exists(literal_path):
        print(f"ERROR: File not found: {literal_path}")
        return None

    with open(literal_path, 'r') as f:
        literal_data = json.load(f)

    # Get the specific scenario data
    scenario_key = f"{model_name}_{scenario}"
    scenario_key_literal = f"{model_name}_third_{scenario}"  # Literal semantics uses third person

    print(f"Looking for politeness key: {scenario_key}")
    print(f"Available politeness keys: {list(politeness_data.keys())[:5]}...")  # Show first 5

    print(f"Looking for literal semantics key: {scenario_key_literal}")
    print(f"Available literal keys: {list(literal_data.keys())[:5]}...")  # Show first 5

    if scenario_key not in politeness_data:
        print(f"ERROR: Scenario {scenario_key} not found in politeness data")
        return None
    if scenario_key_literal not in literal_data:
        print(f"ERROR: Scenario {scenario_key_literal} not found in literal semantics data")
        return None

    utt_dists = politeness_data[scenario_key]
    thetas = literal_data[scenario_key_literal]

    # Extract utterances (same across all states)
    utterances = list(utt_dists["1"].keys())
    states = ["1", "2", "3", "4", "5"]
    n_state = len(states)

    print(f"Found {len(utterances)} utterances and {n_state} states")

    # Prepare data in the format expected by the model
    P_L0 = []
    for utt in utterances:
        if utt in thetas:
            state_probs = thetas[utt]  # Should be a list of 5 values
            if len(state_probs) != n_state:
                print(f"WARNING: utterance {utt} has {len(state_probs)} state probs, expected {n_state}")
            P_L0.append(normalize(state_probs))
        else:
            print(f"WARNING: utterance {utt} not found in literal semantics, using uniform")
            P_L0.append([0.2] * n_state)

    # V_L0[k] = expected state value for utterance k
    V_L0 = []
    for i, utt in enumerate(utterances):
        expected_value = sum([(s+1) * P_L0[i][s] for s in range(n_state)])
        V_L0.append(expected_value)

    return {
        'utterances': utterances,
        'states': states,
        'utt_dists': utt_dists,
        'P_L0': np.array(P_L0),
        'V_L0': np.array(V_L0),
        'n_state': n_state
    }

def debug_main():
    print("=== Debugging NaN KL divergences ===\n")

    # Test data loading
    data = load_expanded_data_debug('llama-instruct', 'app')
    if data is None:
        print("Failed to load data")
        return

    print(f"\n=== Data Quality Check ===")
    print(f"P_L0 shape: {data['P_L0'].shape}")
    print(f"P_L0 range: [{np.min(data['P_L0']):.6f}, {np.max(data['P_L0']):.6f}]")
    print(f"P_L0 has NaN: {np.isnan(data['P_L0']).any()}")
    print(f"P_L0 has inf: {np.isinf(data['P_L0']).any()}")

    # Check row sums (should be 1.0 for normalized probabilities)
    row_sums = np.sum(data['P_L0'], axis=1)
    print(f"P_L0 row sums range: [{np.min(row_sums):.6f}, {np.max(row_sums):.6f}]")

    print(f"\nV_L0 shape: {data['V_L0'].shape}")
    print(f"V_L0 range: [{np.min(data['V_L0']):.6f}, {np.max(data['V_L0']):.6f}]")
    print(f"V_L0 has NaN: {np.isnan(data['V_L0']).any()}")
    print(f"V_L0 has inf: {np.isinf(data['V_L0']).any()}")

    # Check ground truth data
    print(f"\n=== Ground Truth Check ===")
    for state in data['states']:
        gt_data = data['utt_dists'][state]
        gt_values = list(gt_data.values())
        gt_sum = sum(gt_values)
        print(f"State {state}: sum={gt_sum:.6f}, range=[{min(gt_values):.6e}, {max(gt_values):.6f}]")

        if gt_sum == 0:
            print(f"  ⚠️  State {state} has all zero probabilities!")
        elif abs(gt_sum - 1.0) > 0.01:
            print(f"  ⚠️  State {state} probabilities don't sum to ~1.0")

    # Create default MAP parameters for testing
    print(f"\n=== Testing with Default Parameters ===")
    default_params = {
        'alpha': 10.0,
        'phi': 0.5,
        'weights': [0.33, 0.33, 0.34]
    }
    print(f"Using params: {default_params}")

    # Simple KL divergence test
    print(f"\n=== KL Divergence Test ===")
    for state in ['1', '2']:  # Test first 2 states
        gt_probs = [data['utt_dists'][state][utt] for utt in data['utterances']]
        # Create a uniform prediction for testing
        uniform_pred = [1.0/len(data['utterances'])] * len(data['utterances'])

        print(f"State {state}:")
        print(f"  GT sum: {sum(gt_probs):.6f}")
        print(f"  GT zeros: {sum(1 for p in gt_probs if p == 0)}")
        print(f"  Pred sum: {sum(uniform_pred):.6f}")

        # Calculate KL divergence manually
        kl = 0
        epsilon = 1e-10
        for i in range(len(gt_probs)):
            p = gt_probs[i]
            q = uniform_pred[i] + epsilon
            if p > 0:
                kl += p * np.log(p / q)
        print(f"  KL(GT || Uniform): {kl:.6f}")

if __name__ == "__main__":
    debug_main()