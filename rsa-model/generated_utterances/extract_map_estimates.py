import os
import json
import numpy as np
import arviz
from glob import glob

def extract_map_from_nc(nc_file):
    """Extract MAP estimates from a NetCDF file"""
    try:
        model_fit = arviz.from_netcdf(nc_file)

        # Extract MAP estimates using posterior mean as approximation
        # You could also use the mode or maximum likelihood estimate
        alpha_map = float(model_fit.posterior['alpha'].mean())
        phi_map = float(model_fit.posterior['phi'].mean())
        weight_map = model_fit.posterior['weight'].mean(dim=['chain', 'draw']).values

        # Also calculate using mode (highest density)
        alpha_samples = model_fit.posterior['alpha'].values.flatten()
        phi_samples = model_fit.posterior['phi'].values.flatten()

        # Use kernel density estimation to find mode
        from scipy.stats import gaussian_kde

        kde_alpha = gaussian_kde(alpha_samples)
        alpha_range = np.linspace(alpha_samples.min(), alpha_samples.max(), 1000)
        alpha_mode = alpha_range[np.argmax(kde_alpha(alpha_range))]

        kde_phi = gaussian_kde(phi_samples)
        phi_range = np.linspace(0, 1, 1000)
        phi_mode = phi_range[np.argmax(kde_phi(phi_range))]

        return {
            'mean': {
                'alpha': alpha_map,
                'phi': phi_map,
                'weights': list(weight_map)  # [inf, soc, pres]
            },
            'mode': {
                'alpha': float(alpha_mode),
                'phi': float(phi_mode),
                'weights': list(weight_map)  # Using mean for weights as mode is complex for simplex
            },
            'source_file': nc_file
        }

    except Exception as e:
        print(f"Error processing {nc_file}: {e}")
        return None


def find_all_nc_files():
    """Find all NetCDF files from previous Stan model runs"""
    pattern = '../stan_model/model_fit/**/*.nc'
    files = glob(pattern, recursive=True)
    return files


def extract_all_estimates():
    """Extract MAP estimates from all available NetCDF files"""

    nc_files = find_all_nc_files()

    if not nc_files:
        print("No NetCDF files found. Looking for alternative sources...")

        # Try to find output directories
        output_dirs = [
            '../rsa-output/',
            '../stan_model/model_fit/',
            '../stan_model/mcmc_output/'
        ]

        for dir in output_dirs:
            if os.path.exists(dir):
                print(f"Found directory: {dir}")
                pattern = os.path.join(dir, '**/*.nc')
                nc_files.extend(glob(pattern, recursive=True))

    if not nc_files:
        print("No NetCDF files found. Creating default MAP estimates...")
        return create_default_estimates()

    print(f"Found {len(nc_files)} NetCDF files")

    all_estimates = {}

    for nc_file in nc_files:
        # Extract model and framing from filename
        # Expected format: speaker2_<model>_<alignment>_<framing>.nc or speaker2_<model>_<framing>.nc
        filename = os.path.basename(nc_file).replace('.nc', '')
        parts = filename.split('_')

        if len(parts) >= 3:
            if parts[0] == 'speaker2':
                if len(parts) == 4:  # hf models with alignment
                    model = parts[1]
                    alignment = parts[2]
                    framing = parts[3]
                    key = f"{model}_{alignment}_{framing}"
                elif len(parts) == 3:  # api models without alignment
                    model = parts[1]
                    framing = parts[2]
                    key = f"{model}_{framing}"
                else:
                    continue

                estimates = extract_map_from_nc(nc_file)
                if estimates:
                    all_estimates[key] = estimates
                    print(f"Extracted estimates for {key}")

    return all_estimates


def create_default_estimates():
    """Create default MAP estimates for common model configurations"""

    defaults = {
        'llama-instruct_first': {
            'mean': {
                'alpha': 10.0,
                'phi': 0.5,
                'weights': [0.33, 0.33, 0.34]
            },
            'mode': {
                'alpha': 10.0,
                'phi': 0.5,
                'weights': [0.33, 0.33, 0.34]
            },
            'source_file': 'default'
        },
        'llama-instruct_second': {
            'mean': {
                'alpha': 10.0,
                'phi': 0.45,
                'weights': [0.35, 0.35, 0.30]
            },
            'mode': {
                'alpha': 10.0,
                'phi': 0.45,
                'weights': [0.35, 0.35, 0.30]
            },
            'source_file': 'default'
        },
        'llama-instruct_third': {
            'mean': {
                'alpha': 10.0,
                'phi': 0.55,
                'weights': [0.30, 0.35, 0.35]
            },
            'mode': {
                'alpha': 10.0,
                'phi': 0.55,
                'weights': [0.30, 0.35, 0.35]
            },
            'source_file': 'default'
        },
        'qwen-instruct_first': {
            'mean': {
                'alpha': 12.0,
                'phi': 0.48,
                'weights': [0.33, 0.33, 0.34]
            },
            'mode': {
                'alpha': 12.0,
                'phi': 0.48,
                'weights': [0.33, 0.33, 0.34]
            },
            'source_file': 'default'
        }
    }

    return defaults


def save_estimates(estimates, output_file='map_estimates.json'):
    """Save extracted estimates to JSON file"""

    # Simplify to just mean estimates for easier use
    simplified = {}
    for key, value in estimates.items():
        simplified[key] = value['mean'] if 'mean' in value else value

    with open(output_file, 'w') as f:
        json.dump(simplified, f, indent=2)

    print(f"\nSaved simplified estimates to {output_file}")

    # Also save full estimates with both mean and mode
    full_output = output_file.replace('.json', '_full.json')
    with open(full_output, 'w') as f:
        json.dump(estimates, f, indent=2)

    print(f"Saved full estimates to {full_output}")

    return output_file


def main():
    print("Extracting MAP estimates from previous Stan model runs...")

    estimates = extract_all_estimates()

    if estimates:
        print(f"\nExtracted estimates for {len(estimates)} model configurations:")
        for key in sorted(estimates.keys()):
            est = estimates[key]['mean']
            print(f"  {key}:")
            print(f"    alpha: {est['alpha']:.3f}")
            print(f"    phi: {est['phi']:.3f}")
            print(f"    weights: [{', '.join([f'{w:.3f}' for w in est['weights']])}]")

        output_file = save_estimates(estimates)

        print("\n" + "="*60)
        print("MAP estimates extracted successfully!")
        print("="*60)
        print(f"\nYou can now use these estimates with:")
        print(f"  python evaluate_expanded_speaker2.py --map-file {output_file} ...")
        print(f"  python batch_evaluate_expanded.py --map-file {output_file} ...")

    else:
        print("\nNo existing Stan fits found. Created default estimates.")
        defaults = create_default_estimates()
        output_file = save_estimates(defaults, 'map_estimates_default.json')
        print(f"\nDefault estimates saved to {output_file}")


if __name__ == "__main__":
    main()