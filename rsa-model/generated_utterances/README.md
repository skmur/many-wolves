# Expanded Utterance Evaluation

This directory contains models and scripts for evaluating RSA models on expanded utterance sets (25 model-generated utterances per scenario instead of 8 canned utterances).

## Files

- `speaker2_expanded_forward.stan` - Stan model for forward pass with fixed parameters
- `rsa-s2model-expanded-forward.wppl` - WebPPL model for forward pass evaluation
- `evaluate_expanded_speaker2.py` - Main evaluation script
- `batch_evaluate_expanded.py` - Batch evaluation across all scenarios
- `extract_map_estimates.py` - Extract MAP estimates from previous toy domain fits
- `fit_speaker2_model.py` - Original fitting script (kept for reference)

## Usage

### 1. Extract MAP estimates from previous toy domain inference
```bash
cd /n/home10/smurthy/two-wolves/rsa-model/generated_utterances
python extract_map_estimates.py
```
This creates `map_estimates.json` with parameters from the 8-utterance model.

### 2. Evaluate with MAP estimates only
```bash
python evaluate_expanded_speaker2.py -s app -m llama-instruct
```

### 3. Evaluate with MAP estimates AND random baseline
```bash
python evaluate_expanded_speaker2.py -s app -m llama-instruct --random-baseline
```

### 4. Batch evaluate all scenarios
```bash
python batch_evaluate_expanded.py -m llama-instruct --map-file map_estimates.json
```

### 5. With random baseline comparison
```bash
python batch_evaluate_expanded.py -m llama-instruct --map-file map_estimates.json --random-baseline --n-random 10
```

## Options

- `-s, --scenario`: Scenario name (e.g., 'app', 'review')
- `-m, --model`: Model name (e.g., 'llama-instruct', 'qwen-instruct')
- `-f, --framing`: Framing type (first/second/third), default: first
- `--map-file`: Path to MAP estimates JSON file
- `--random-baseline`: Include random baseline comparison
- `--n-random`: Number of random initializations (default: 10)

## Output

Results are saved in the `output/` subdirectory:
- `{model}_{scenario}_{framing}_map.json` - MAP evaluation results
- `{model}_{scenario}_{framing}_random.json` - Random baseline results
- `{model}_summary.json` - Summary across all scenarios
- `{model}_summary.csv` - Summary table in CSV format

## Metrics

- **KL Divergence**: Measures distance between RSA predictions and LLM ground truth
- Lower KL = better fit
- Comparison shows how much better MAP estimates are vs random parameters