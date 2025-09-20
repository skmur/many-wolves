import numpy as np
from cmdstanpy import CmdStanModel
import json
import pickle
import pandas as pd
import os
import arviz
from scipy.special import softmax
from scipy.stats import entropy
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("-s", "--scenario", help="Scenario name (e.g., 'app', 'review', etc.)", type=str, required=True)
parser.add_argument("-m", "--model", help="Model name (e.g., 'llama-instruct', 'qwen-instruct')", type=str, required=True)
parser.add_argument("-f", "--framing", help="Framing type (first/second/third)", type=str, default="first")
parser.add_argument("--map-file", help="Path to MAP estimates file", type=str, default=None)
parser.add_argument("--random-baseline", help="Run random baseline", action="store_true")
parser.add_argument("--n-random", help="Number of random initializations", type=int, default=10)
args = parser.parse_args()


def normalize(scores):
    total = np.sum(scores)
    if total == 0:
        return np.ones_like(scores) / len(scores)
    return np.array(scores) / total


def kl_divergence(p, q):
    """Calculate KL divergence KL(p || q)"""
    p = np.array(p)
    q = np.array(q)
    # Add small epsilon to avoid log(0)
    epsilon = 1e-10
    q = q + epsilon
    q = q / np.sum(q)

    kl = 0
    for i in range(len(p)):
        if p[i] > 0:
            kl += p[i] * np.log(p[i] / q[i])
    return kl


def load_map_estimates(model_name, framing, map_file=None):
    """Load MAP estimates from previous toy domain inference"""

    if map_file:
        # Load from specified file
        with open(map_file, 'r') as f:
            map_estimates = json.load(f)
            key = f"{model_name}_{framing}"
            if key in map_estimates:
                return map_estimates[key]

    # Try to load from NetCDF files if they exist
    nc_path = f'../stan_model/model_fit/speaker2/hf/speaker2_{model_name}_{framing}.nc'
    if os.path.exists(nc_path):
        model_fit = arviz.from_netcdf(nc_path)

        # Extract MAP estimates (using mean as approximation)
        alpha_map = float(model_fit.posterior['alpha'].mean())
        phi_map = float(model_fit.posterior['phi'].mean())
        weight_map = model_fit.posterior['weight'].mean(dim=['chain', 'draw']).values

        return {
            'alpha': alpha_map,
            'phi': phi_map,
            'weights': list(weight_map)
        }

    # Default parameters if no estimates found
    print(f"Warning: No MAP estimates found for {model_name}_{framing}, using defaults")
    return {
        'alpha': 10.0,
        'phi': 0.5,
        'weights': [0.33, 0.33, 0.34]  # inf, soc, pres
    }


def load_expanded_data(model_name, scenario):
    """Load the expanded utterance data"""

    # Load politeness (utterance choice) data
    politeness_path = f'../../llm-output/politeness/hf-expanded/politeness-{model_name}-mc-5stars.json'
    with open(politeness_path, 'r') as f:
        politeness_data = json.load(f)

    # Load literal semantics data
    literal_path = f'../../llm-output/literal_semantics/hf-expanded/literal_semantics-{model_name}-mc-5stars.json'
    with open(literal_path, 'r') as f:
        literal_data = json.load(f)

    # Get the specific scenario data
    scenario_key = f"{model_name}_{scenario}"
    scenario_key_literal = f"{model_name}_third_{scenario}"  # Literal semantics uses third person

    if scenario_key not in politeness_data:
        raise ValueError(f"Scenario {scenario_key} not found in politeness data")
    if scenario_key_literal not in literal_data:
        raise ValueError(f"Scenario {scenario_key_literal} not found in literal semantics data")

    utt_dists = politeness_data[scenario_key]
    thetas = literal_data[scenario_key_literal]

    # Extract utterances (same across all states)
    utterances = list(utt_dists["1"].keys())
    states = ["1", "2", "3", "4", "5"]
    n_state = len(states)

    # Prepare data in the format expected by the model
    # P_L0[k, n] = P(state n | utterance k) normalized
    P_L0 = []
    for utt in utterances:
        if utt in thetas:
            state_probs = thetas[utt]  # Already a list of 5 values
            P_L0.append(normalize(state_probs))
        else:
            print(f"Warning: utterance {utt} not found in literal semantics, using uniform")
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


def run_forward_pass_stan(data, params, verbose=True):
    """Run forward pass through Stan model with fixed parameters"""

    model_path = 'speaker2_expanded_forward.stan'
    sm = CmdStanModel(stan_file=model_path)

    stan_data = {
        "N": data['n_state'],
        "K": len(data['utterances']),
        "P_L0": data['P_L0'].tolist(),
        "V_L0": data['V_L0'].tolist(),
        "J": 3,
        "M": 11,
        "possible_phi": np.linspace(0, 1, 11).tolist(),
        "state_value": np.arange(data['n_state']) + 1,
        # Fixed parameters
        "alpha_fixed": params['alpha'],
        "phi_fixed": params['phi'],
        "weight_fixed": params['weights']
    }

    # Run the model (no sampling needed, just forward pass)
    fit = sm.sample(
        data=stan_data,
        chains=1,
        iter_warmup=1,
        iter_sampling=1,
        show_progress=False,
        show_console=False,
        fixed_param=True
    )

    # Extract predictions
    predictions = {}
    stan_output = fit.stan_variable('predicted_dist')

    for i, state in enumerate(data['states']):
        pred_dist = stan_output[0, i, :]  # First (only) sample, state i
        pred_dict = {utt: float(pred_dist[j]) for j, utt in enumerate(data['utterances'])}
        predictions[state] = pred_dict

    # Calculate KL divergences
    kl_divergences = []
    for state in data['states']:
        ground_truth = data['utt_dists'][state]
        predicted = predictions[state]

        # Ensure same ordering
        gt_probs = [ground_truth[utt] for utt in data['utterances']]
        pred_probs = [predicted[utt] for utt in data['utterances']]

        kl = kl_divergence(gt_probs, pred_probs)
        kl_divergences.append(kl)

        if verbose:
            print(f"State {state} KL divergence: {kl:.4f}")

    avg_kl = np.mean(kl_divergences)
    if verbose:
        print(f"Average KL divergence: {avg_kl:.4f}")

    return {
        'predictions': predictions,
        'kl_divergences': kl_divergences,
        'avg_kl': avg_kl,
        'parameters': params
    }


def run_random_baseline(data, n_random=10, verbose=True):
    """Run random baseline with multiple random initializations"""

    results = []

    for i in range(n_random):
        # Generate random parameters
        random_params = {
            'alpha': np.random.uniform(0, 20),
            'phi': np.random.uniform(0, 1),
            'weights': np.random.dirichlet([1, 1, 1]).tolist()  # Ensures sum to 1
        }

        if verbose:
            print(f"\nRandom initialization {i+1}/{n_random}")
            print(f"  Alpha: {random_params['alpha']:.3f}")
            print(f"  Phi: {random_params['phi']:.3f}")
            print(f"  Weights: {[f'{w:.3f}' for w in random_params['weights']]}")

        result = run_forward_pass_stan(data, random_params, verbose=False)
        results.append(result)

        if verbose:
            print(f"  Average KL: {result['avg_kl']:.4f}")

    # Aggregate results
    all_kls = [r['avg_kl'] for r in results]

    return {
        'all_results': results,
        'mean_kl': np.mean(all_kls),
        'std_kl': np.std(all_kls),
        'min_kl': np.min(all_kls),
        'max_kl': np.max(all_kls)
    }


def main():
    np.random.seed(42)

    print(f"Evaluating expanded model for {args.model}_{args.scenario}")

    # Load data
    data = load_expanded_data(args.model, args.scenario)
    print(f"Loaded {len(data['utterances'])} utterances for {len(data['states'])} states")

    # Load MAP estimates and run forward pass
    map_params = load_map_estimates(args.model, args.framing, args.map_file)
    print(f"\nMAP estimates:")
    print(f"  Alpha: {map_params['alpha']:.3f}")
    print(f"  Phi: {map_params['phi']:.3f}")
    print(f"  Weights (inf, soc, pres): {[f'{w:.3f}' for w in map_params['weights']]}")

    print("\n=== Forward pass with MAP estimates ===")
    map_results = run_forward_pass_stan(data, map_params)

    # Save results
    os.makedirs('output', exist_ok=True)

    output_file = f"output/{args.model}_{args.scenario}_{args.framing}_map.json"
    with open(output_file, 'w') as f:
        json.dump(map_results, f, indent=2)
    print(f"\nMAP results saved to {output_file}")

    # Run random baseline if requested
    if args.random_baseline:
        print(f"\n=== Random baseline ({args.n_random} initializations) ===")
        random_results = run_random_baseline(data, args.n_random)

        print(f"\nRandom baseline summary:")
        print(f"  Mean KL: {random_results['mean_kl']:.4f} ± {random_results['std_kl']:.4f}")
        print(f"  Min KL: {random_results['min_kl']:.4f}")
        print(f"  Max KL: {random_results['max_kl']:.4f}")

        output_file = f"output/{args.model}_{args.scenario}_{args.framing}_random.json"
        with open(output_file, 'w') as f:
            json.dump(random_results, f, indent=2)
        print(f"Random results saved to {output_file}")

        # Compare
        print(f"\n=== Comparison ===")
        print(f"MAP estimate KL: {map_results['avg_kl']:.4f}")
        print(f"Random baseline mean KL: {random_results['mean_kl']:.4f}")
        print(f"Improvement: {(random_results['mean_kl'] - map_results['avg_kl']) / random_results['mean_kl'] * 100:.1f}%")


if __name__ == "__main__":
    main()