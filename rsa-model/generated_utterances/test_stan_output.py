import numpy as np
import json
from cmdstanpy import CmdStanModel

def test_stan_model():
    print("=== Testing Stan Model Output ===\n")

    # Load a small subset of data for testing
    politeness_path = f'../../llm-output/politeness/hf-expanded/politeness-llama-instruct-mc-5stars.json'
    literal_path = f'../../llm-output/literal_semantics/hf-expanded/literal_semantics-llama-instruct-mc-5stars.json'

    with open(politeness_path, 'r') as f:
        politeness_data = json.load(f)
    with open(literal_path, 'r') as f:
        literal_data = json.load(f)

    # Get data for app scenario
    utt_dists = politeness_data['llama-instruct_app']
    thetas = literal_data['llama-instruct_third_app']

    # Use just first 3 utterances for debugging
    utterances = list(utt_dists["1"].keys())[:3]
    states = ["1", "2", "3", "4", "5"]
    n_state = len(states)

    print(f"Testing with {len(utterances)} utterances: {utterances}")

    # Prepare data
    P_L0 = []
    for utt in utterances:
        state_probs = thetas[utt]
        # Normalize to sum to 1
        total = sum(state_probs)
        if total > 0:
            P_L0.append([p/total for p in state_probs])
        else:
            P_L0.append([0.2] * n_state)

    V_L0 = []
    for i, utt in enumerate(utterances):
        expected_value = sum([(s+1) * P_L0[i][s] for s in range(n_state)])
        V_L0.append(expected_value)

    print(f"\nP_L0 (normalized probabilities):")
    for i, utt in enumerate(utterances):
        print(f"  {utt[:30]}: {[f'{p:.3f}' for p in P_L0[i]]}")

    print(f"\nV_L0 (expected values): {[f'{v:.3f}' for v in V_L0]}")

    # Test parameters
    test_params = {
        'alpha': 10.0,
        'phi': 0.5,
        'weights': [0.33, 0.33, 0.34]
    }

    # Prepare Stan data
    stan_data = {
        "N": n_state,
        "K": len(utterances),
        "P_L0": P_L0,
        "V_L0": V_L0,
        "J": 3,
        "M": 11,
        "possible_phi": np.linspace(0, 1, 11).tolist(),
        "state_value": list(range(1, n_state + 1)),
        "alpha_fixed": test_params['alpha'],
        "phi_fixed": test_params['phi'],
        "weight_fixed": test_params['weights']
    }

    print(f"\nStan data prepared:")
    print(f"  N={stan_data['N']}, K={stan_data['K']}")
    print(f"  alpha_fixed={stan_data['alpha_fixed']}")
    print(f"  phi_fixed={stan_data['phi_fixed']}")
    print(f"  weight_fixed={stan_data['weight_fixed']}")

    # Run Stan model
    print(f"\n=== Running Stan Model ===")
    try:
        model_path = 'speaker2_expanded_forward.stan'
        sm = CmdStanModel(stan_file=model_path)

        fit = sm.sample(
            data=stan_data,
            chains=1,
            iter_warmup=1,
            iter_sampling=1,
            show_progress=False,
            show_console=False,
            fixed_param=True
        )

        print("✓ Stan sampling completed")

        # Extract outputs
        predicted_dist = fit.stan_variable('predicted_dist')
        print(f"predicted_dist shape: {predicted_dist.shape}")

        # Check outputs for each state
        for n in range(n_state):
            state_dist = predicted_dist[0, n, :]  # First (only) sample, state n
            print(f"\nState {n+1} predicted distribution:")
            print(f"  Raw values: {state_dist}")
            print(f"  Sum: {np.sum(state_dist):.6f}")
            print(f"  Min: {np.min(state_dist):.6e}")
            print(f"  Max: {np.max(state_dist):.6f}")
            print(f"  Has NaN: {np.isnan(state_dist).any()}")
            print(f"  Has inf: {np.isinf(state_dist).any()}")

            if np.sum(state_dist) > 0:
                normalized = state_dist / np.sum(state_dist)
                print(f"  Normalized: {normalized}")
            else:
                print(f"  ⚠️  All probabilities are zero!")

        # Compare with ground truth for state 1
        print(f"\n=== Comparison with Ground Truth (State 1) ===")
        gt_state_1 = [utt_dists['1'][utt] for utt in utterances]
        pred_state_1 = predicted_dist[0, 0, :]

        print(f"Ground truth: {[f'{p:.6f}' for p in gt_state_1]}")
        print(f"Predicted:    {[f'{p:.6f}' for p in pred_state_1]}")

        # Manual KL calculation
        if np.sum(pred_state_1) > 0 and not np.isnan(pred_state_1).any():
            pred_normalized = pred_state_1 / np.sum(pred_state_1)
            kl = 0
            epsilon = 1e-10
            for i in range(len(gt_state_1)):
                p = gt_state_1[i]
                q = pred_normalized[i] + epsilon
                if p > 0:
                    kl += p * np.log(p / q)
            print(f"Manual KL divergence: {kl:.6f}")
        else:
            print(f"Cannot calculate KL - predictions invalid")

    except Exception as e:
        print(f"✗ Error running Stan model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_stan_model()