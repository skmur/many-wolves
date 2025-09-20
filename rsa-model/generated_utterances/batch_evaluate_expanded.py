import subprocess
import json
import os
import numpy as np
import pandas as pd
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("-m", "--model", help="Model name (e.g., 'llama-instruct', 'qwen-instruct')", type=str, required=True)
parser.add_argument("--map-file", help="Path to MAP estimates file", type=str, default=None)
parser.add_argument("--random-baseline", help="Run random baseline", action="store_true")
parser.add_argument("--n-random", help="Number of random initializations", type=int, default=10)
args = parser.parse_args()


def get_available_scenarios(model_name):
    """Get all available scenarios from the expanded data"""
    politeness_path = f'../../llm-output/politeness/hf-expanded/politeness-{model_name}-mc-5stars.json'

    if not os.path.exists(politeness_path):
        print(f"Warning: File not found {politeness_path}")
        return []

    with open(politeness_path, 'r') as f:
        data = json.load(f)

    # Extract scenario names from keys like "llama-instruct_app"
    scenarios = []
    for key in data.keys():
        if key.startswith(model_name):
            scenario = key.replace(f"{model_name}_", "")
            scenarios.append(scenario)

    return sorted(set(scenarios))


def run_evaluation(model, scenario, framing="first", map_file=None, random_baseline=False, n_random=10):
    """Run evaluation for a single scenario"""

    cmd = [
        "python", "evaluate_expanded_speaker2.py",
        "-s", scenario,
        "-m", model,
        "-f", framing
    ]

    if map_file:
        cmd.extend(["--map-file", map_file])

    if random_baseline:
        cmd.append("--random-baseline")
        cmd.extend(["--n-random", str(n_random)])

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Error running evaluation for {scenario}:")
        print(result.stderr)
        return None

    # Load the results
    map_file = f"output/{model}_{scenario}_{framing}_map.json"
    if os.path.exists(map_file):
        with open(map_file, 'r') as f:
            map_results = json.load(f)
    else:
        map_results = None

    random_file = f"output/{model}_{scenario}_{framing}_random.json"
    if random_baseline and os.path.exists(random_file):
        with open(random_file, 'r') as f:
            random_results = json.load(f)
    else:
        random_results = None

    return {
        'scenario': scenario,
        'map_results': map_results,
        'random_results': random_results
    }


def compile_results(all_results, model_name):
    """Compile all results into a summary"""

    summary = {
        'model': model_name,
        'scenarios': {},
        'overall': {}
    }

    map_kls = []
    random_mean_kls = []

    for result in all_results:
        if result is None:
            continue

        scenario = result['scenario']
        summary['scenarios'][scenario] = {}

        if result['map_results']:
            summary['scenarios'][scenario]['map_kl'] = result['map_results']['avg_kl']
            map_kls.append(result['map_results']['avg_kl'])

        if result['random_results']:
            summary['scenarios'][scenario]['random_mean_kl'] = result['random_results']['mean_kl']
            summary['scenarios'][scenario]['random_std_kl'] = result['random_results']['std_kl']
            random_mean_kls.append(result['random_results']['mean_kl'])

    # Overall statistics
    if map_kls:
        summary['overall']['map_mean_kl'] = np.mean(map_kls)
        summary['overall']['map_std_kl'] = np.std(map_kls)

    if random_mean_kls:
        summary['overall']['random_mean_kl'] = np.mean(random_mean_kls)

    if map_kls and random_mean_kls:
        improvement = (np.mean(random_mean_kls) - np.mean(map_kls)) / np.mean(random_mean_kls) * 100
        summary['overall']['improvement_percent'] = improvement

    return summary


def create_summary_table(summary):
    """Create a pandas DataFrame for better visualization"""

    rows = []
    for scenario, data in summary['scenarios'].items():
        row = {'scenario': scenario}
        if 'map_kl' in data:
            row['MAP_KL'] = f"{data['map_kl']:.4f}"
        if 'random_mean_kl' in data:
            row['Random_KL'] = f"{data['random_mean_kl']:.4f} ± {data['random_std_kl']:.4f}"
        if 'map_kl' in data and 'random_mean_kl' in data:
            improvement = (data['random_mean_kl'] - data['map_kl']) / data['random_mean_kl'] * 100
            row['Improvement'] = f"{improvement:.1f}%"
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def main():
    # Get available scenarios
    scenarios = get_available_scenarios(args.model)

    if not scenarios:
        print(f"No scenarios found for model {args.model}")
        return

    print(f"Found {len(scenarios)} scenarios for {args.model}:")
    print(scenarios)

    # Run evaluations
    all_results = []
    for i, scenario in enumerate(scenarios):
        print(f"\n{'='*60}")
        print(f"Processing scenario {i+1}/{len(scenarios)}: {scenario}")
        print(f"{'='*60}")

        result = run_evaluation(
            args.model,
            scenario,
            framing="first",
            map_file=args.map_file,
            random_baseline=args.random_baseline,
            n_random=args.n_random
        )
        all_results.append(result)

    # Compile and save results
    summary = compile_results(all_results, args.model)

    output_file = f"output/{args.model}_summary.json"
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {output_file}")

    # Create and display summary table
    df = create_summary_table(summary)
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print(df.to_string(index=False))

    # Print overall statistics
    print("\n" + "="*60)
    print("OVERALL STATISTICS")
    print("="*60)
    if 'map_mean_kl' in summary['overall']:
        print(f"MAP mean KL: {summary['overall']['map_mean_kl']:.4f} ± {summary['overall']['map_std_kl']:.4f}")
    if 'random_mean_kl' in summary['overall']:
        print(f"Random mean KL: {summary['overall']['random_mean_kl']:.4f}")
    if 'improvement_percent' in summary['overall']:
        print(f"Overall improvement: {summary['overall']['improvement_percent']:.1f}%")

    # Save table as CSV
    csv_file = f"output/{args.model}_summary.csv"
    df.to_csv(csv_file, index=False)
    print(f"\nSummary table saved to {csv_file}")


if __name__ == "__main__":
    main()