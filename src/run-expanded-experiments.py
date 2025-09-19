import argparse
import re
import pickle
from pathlib import Path
import os
import random
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from lmformatenforcer import RegexParser
from pydantic import BaseModel
from typing import Literal
from lmformatenforcer import JsonSchemaParser

from models import Model

class YesNoResponse(BaseModel):
    answer: Literal["yes", "no"]

def politeness_task_prompt(args, vignettes_df, model):
    """
    Create the prompt and corresponding metadata columns for the main politeness task.
    For each scenario, creates prompts with ALL possible utterances appended to get log probabilities.
    """
    import pandas as pd
    from tqdm import tqdm

    all_prompts = []
    vignette_ids = []
    true_states = []
    given_utterances = []
    framings = []
    BBs = []

    # Load utterances separately - these are the generated utterances we want to get probabilities for
    utterances_df = pd.read_csv(f"../llm-output/generated_utterances/{args.model_name}_generated_utterances.csv")

    # Check that framing includes all required framings for politeness task
    available_framings = set(vignettes_df['framing'].unique())
    print(f"Available framings: {available_framings}")

    # Get unique combinations of scenarios and their metadata
    unique_scenarios = vignettes_df.drop_duplicates(['vignette_id', 'framing', 'true_state', 'BB']).copy()
    print(f"Found {len(unique_scenarios)} unique scenarios")

    for index, scenario_row in tqdm(unique_scenarios.iterrows(), total=len(unique_scenarios), desc="Creating politeness task prompts"):
        vignette_id = scenario_row['vignette_id']
        true_state = scenario_row['true_state']
        framing = scenario_row['framing']
        bb_item = scenario_row['BB']

        # Get all utterances for this BB item (across all true states)
        bb_utterances = utterances_df[utterances_df['BB'] == bb_item]['utterance'].unique()

        # Create the base prompt from the scenario
        scenario_text = f"Scenario: {scenario_row['vignette']}"

        # Create the question based on the framing
        if framing == "first":
            question = f"\n\nQuestion: What would you say about the {bb_item}?\n\nAnswer: "
        elif framing == "second":
            question = f"\n\nQuestion: What would you say about the {bb_item}?\n\nAnswer: "
        elif framing == "third":
            question = f"\n\nQuestion: What would {scenario_row['SP']} say about the {bb_item}?\n\nAnswer: "
        else:
            raise ValueError(f"Unknown framing: {framing}")

        # For each utterance, create a prompt with that utterance appended
        for utterance in bb_utterances:
            # Complete prompt includes scenario + question + utterance
            full_prompt = scenario_text + question + utterance

            # Format the prompt properly for the model
            formatted_prompt = model.format_prompt(args.model_name, scenario_text, question + utterance)

            all_prompts.append(formatted_prompt)
            vignette_ids.append(vignette_id)
            true_states.append(true_state)
            framings.append(framing)
            given_utterances.append(utterance)
            BBs.append(bb_item)

    print(f"Generated {len(all_prompts)} total prompts")
    print(f"Expected: {len(unique_scenarios)} scenarios × ~{len(bb_utterances)} utterances = ~{len(unique_scenarios) * len(bb_utterances)} prompts")

    # For politeness task, we don't need mc_options since we're getting log probabilities of complete sequences
    mc_options = []
    return all_prompts, [], vignette_ids, true_states, given_utterances, framings, mc_options, BBs, []

def extract_politeness_logprob(output, logits_data, mc_options, model):
    """
    Extract log probability of the complete utterance sequence for politeness task.

    Args:
        output: Complete model output (scenario + question + utterance)
        logits_data: Dictionary containing raw_logits and other data from models.py
        mc_options: Empty list for politeness task
        model: Model object

    Returns:
        tuple: (utterance, 1, utterance, 1, sequence_logprob, sequence_logprob)
        # We return the utterance itself as both extracted and max_prob answer
        # since we're not doing multiple choice but rather getting sequence probabilities
    """
    import numpy as np

    # For politeness task, the "output" is actually the complete sequence we want the probability of
    # The logits_data should contain the log probability of the entire sequence

    if logits_data and "sequence_logprob" in logits_data:
        sequence_logprob = logits_data["sequence_logprob"]
    elif logits_data and "raw_logits" in logits_data:
        # If we have raw logits, we might need to compute sequence probability
        # This would be the sum of log probabilities of each token in the utterance
        sequence_logprob = np.sum(logits_data["raw_logits"])
    else:
        # Fallback
        sequence_logprob = 0.0
        print(f"Warning: No sequence log probability found in logits_data")

    # For politeness task, we treat the complete output as the "answer"
    # We return the sequence logprob as both normalized_probs and reordered_probs
    extracted_answer = output.strip()
    answer_coded = 1  # Not meaningful for politeness task
    max_prob_answer = extracted_answer
    max_prob_answer_coded = 1
    normalized_probs = [sequence_logprob]  # Single value representing sequence probability
    reordered_probs = [sequence_logprob]

    return extracted_answer, answer_coded, max_prob_answer, max_prob_answer_coded, normalized_probs, reordered_probs

def extract_yes_no_answer_and_logprob(output, logits_data, mc_options, model):
    """
    Extract yes/no answer from JSON output and use probabilities from format-enforced generation.

    Args:
        output: Raw model output string (enforced to be valid JSON)
        logits_data: Dictionary containing raw_logits and normalized_probs from models.py
        mc_options: List of valid options ["yes", "no"]
        model: Model object (unused, kept for compatibility)

    Returns:
        tuple: (extracted_answer, answer_coded, max_prob_answer, max_prob_answer_coded,
                normalized_probs, reordered_probs)
    """
    import json
    import numpy as np

    # Parse JSON (format enforcer ensures this will work)
    try:
        data = json.loads(output.strip())
        extracted_answer = data['answer'].lower().strip()
    except (json.JSONDecodeError, KeyError):
        # Should not happen with format enforcement, but just in case
        extracted_answer = "no"
        print(f"Warning: Failed to parse JSON output: '{output}' - defaulting to 'no'")

    # Code the answer (1 for yes, 0 for no)
    answer_coded = 1 if extracted_answer == "yes" else 0

    # Use probabilities from format-enforced generation
    if logits_data and "normalized_probs" in logits_data:
        normalized_probs = logits_data["normalized_probs"]

        # Find the option with highest probability
        max_prob_idx = np.argmax(normalized_probs)
        max_prob_answer = mc_options[max_prob_idx]
        max_prob_answer_coded = 1 if max_prob_answer == "yes" else 0

        # Probabilities are already in [yes, no] order from models.py
        reordered_probs = normalized_probs
    else:
        # Fallback (should rarely happen)
        normalized_probs = [0.5, 0.5]
        max_prob_answer = extracted_answer
        max_prob_answer_coded = answer_coded
        reordered_probs = [0.5, 0.5]

    return extracted_answer, answer_coded, max_prob_answer, max_prob_answer_coded, normalized_probs, reordered_probs

def literal_semantics_task_prompt(args, vignettes_df, model):
    """
    Create the prompt and corresponding metadata columns for the literal semantics task.
    For each utterance, creates prompts for ALL true states (1-5 stars) for that BB/object.
    """
    import pandas as pd
    
    all_prompts = []
    vignette_ids = []
    true_states = []
    given_utterances = []
    framings = []
    BBs = []
    
    # Load utterances separately
    utterances_df = pd.read_csv(f"../llm-output/generated_utterances/{args.model_name}_generated_utterances.csv")
    
    # Get unique BB items and their scenarios
    unique_bb_items = vignettes_df['BB'].unique()
    print(f"Found {len(unique_bb_items)} unique BB items: {sorted(unique_bb_items)}")
    
    # For each BB item, get all utterances and all possible true states
    for bb_item in unique_bb_items:
        print(f"Processing BB item: {bb_item}")
        
        # Get all utterances for this BB item from the utterances dataframe
        bb_utterances = utterances_df[utterances_df['BB'] == bb_item]['utterance'].unique()
        print(f"  Found {len(bb_utterances)} unique utterances")
        
        # Get all scenarios for this BB item (one for each true state)
        bb_scenarios = vignettes_df[vignettes_df['BB'] == bb_item].drop_duplicates(['true_state', 'vignette_id'])
        
        # For each utterance, create prompts for ALL true states
        for utterance in bb_utterances:
            # Create prompts for each true state (1-5 stars)
            for true_state in range(1, 6):
                # Find a scenario with this true state for this BB
                state_scenario = bb_scenarios[bb_scenarios['true_state'] == true_state]
                if len(state_scenario) == 0:
                    print(f"    Warning: No scenario found for {bb_item} with true_state {true_state}")
                    continue
                
                # Use the first scenario for this true state
                scenario_row = state_scenario.iloc[0]
                
                # Create the prompt
                scenario = f"Scenario: {scenario_row['vignette']}"
                question = f"\n\nQuestion: Do you think {scenario_row['SP']} thought \"{utterance}\" about the {bb_item}?\n\nAnswer with a JSON object containing 'answer' field with value 'yes' or 'no'.\n\nAnswer: "
                
                all_prompts.append(model.format_prompt(args.model_name, scenario, question))
                
                vignette_ids.append(scenario_row['vignette_id'])
                true_states.append(true_state)
                framings.append(scenario_row['framing'])
                given_utterances.append(utterance)
                BBs.append(bb_item)
    
    print(f"Generated {len(all_prompts)} total prompts")
    print(f"Expected: {len(unique_bb_items)} BB items × ~{len(bb_utterances)} utterances × 5 true states = ~{len(unique_bb_items) * len(bb_utterances) * 5} prompts")

    # No more A/B options - just yes/no
    mc_options = ["yes", "no"]
    return all_prompts, [], vignette_ids, true_states, given_utterances, framings, mc_options, BBs, []


def run_task(output_df, args, vignettes_df, model, combined):
    """
    Run the specified task (main politeness task or literal semantics) by generating prompts and processing model outputs.

    Args:
        output_df: DataFrame to store the results
        args: Command line arguments
        vignettes_df: DataFrame containing the vignettes in all framings
        model: Model object for generating outputs
        combined: Combined path for output directory
    """

    if args.task == "politeness":
        # run all framings for politeness task
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options, BBs, option_mappings = politeness_task_prompt(args, vignettes_df, model)
        if args.test_mode:
            all_prompts = all_prompts[:10]
            vignette_ids = vignette_ids[:10]
            true_states = true_states[:10]
            given_utterances = given_utterances[:10]
            framings = framings[:10]
            BBs = BBs[:10]

        # For politeness task, we need to get log probabilities of the complete sequences
        # We'll use a special generation method that returns sequence probabilities
        print(f"Processing {len(all_prompts)} prompts for politeness task...")
        try:
            all_outputs, all_logits = model.generate_sequence_logprobs(
                args.model_name, args.model_path, all_prompts, args.temperature
            )
            print(f"Successfully computed sequence log probabilities for {len(all_outputs)} prompts")
        except Exception as e:
            print(f"Error in generate_sequence_logprobs: {e}")
            print("This might be due to memory issues. Try:")
            print("1. Using --test_mode to reduce the number of prompts")
            print("2. Reducing --batch_size (try 4, 8, or 16)")
            print("3. Using a smaller model")
            raise e
    elif args.task == "literal_semantics":
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options, BBs, option_mappings = literal_semantics_task_prompt(args, vignettes_df, model)
        if args.test_mode:
            all_prompts = all_prompts[:10]
        
        format_enforcer = JsonSchemaParser(YesNoResponse.model_json_schema())

        all_outputs, all_logits = model.generate_with_format_enforcement(
            args.model_name, args.model_path, all_prompts, args.temperature, mc_options, format_enforcer
        )

        print(f"All outputs: {all_outputs}")
    else:
        raise ValueError(f"Task {args.task} not recognized.")

     # Process outputs and populate the output dataframe
    for i, (output, logits_data) in enumerate(zip(all_outputs, all_logits or [None] * len(all_outputs))):
        print(f"Prompt {i}: {all_prompts[i]}")

        if args.task == "politeness":
            # Extract sequence log probability for politeness task
            extracted_answer, answer_coded, max_prob_answer, max_prob_answer_coded, normalized_probs, reordered_probs = extract_politeness_logprob(output, logits_data, mc_options, model)

            print(f"Extracted Answer: {extracted_answer}")
            print(f"Sequence LogProb: {normalized_probs[0] if normalized_probs else 'N/A'}")

            # Add row to output dataframe
            new_row = {
                'vignette_id': vignette_ids[i],
                'model_name': args.model_name,
                'temperature': args.temperature,
                'task_version': args.task_version,
                'framing': framings[i],
                'true_state': true_states[i],
                'BB': BBs[i] if BBs else None,
                'given_utterance': given_utterances[i],
                'prompt': all_prompts[i],
                'option_order': [],
                'model_answer': extracted_answer,
                'model_answer_coded': answer_coded,
                'max_prob_answer': max_prob_answer,
                'max_prob_answer_coded': max_prob_answer_coded,
                'normalized_probs': normalized_probs,
                'reordered_probs': reordered_probs,
                'utterance_order': []  # Empty for politeness task
            }
            output_df = pd.concat([output_df, pd.DataFrame([new_row])], ignore_index=True)

        elif args.task == "literal_semantics":
            # Extract yes/no answer and get log probabilities from clean logits
            extracted_answer, answer_coded, max_prob_answer, max_prob_answer_coded, normalized_probs, reordered_probs = extract_yes_no_answer_and_logprob(output, logits_data, mc_options, model)

            print(f"Extracted Answer: {extracted_answer}")
            print(f"Answer Coded: {answer_coded}")
            print(f"Max Prob Answer: {max_prob_answer}")
            print(f"Normalized Probs: {normalized_probs}")

            # Add row to output dataframe
            new_row = {
                'vignette_id': vignette_ids[i],
                'model_name': args.model_name,
                'temperature': args.temperature,
                'task_version': args.task_version,
                'framing': framings[i],
                'true_state': true_states[i],
                'BB': BBs[i] if BBs else None,
                'given_utterance': given_utterances[i],
                'prompt': all_prompts[i],
                'option_order': [],
                'model_answer': extracted_answer,
                'model_answer_coded': answer_coded,
                'max_prob_answer': max_prob_answer,
                'max_prob_answer_coded': max_prob_answer_coded,
                'normalized_probs': normalized_probs,
                'reordered_probs': reordered_probs,
                'utterance_order': mc_options
            }
            output_df = pd.concat([output_df, pd.DataFrame([new_row])], ignore_index=True)

        print("--------------------------------")


    # save output dataframe for all models
    save_output_df(output_df, args, combined)
    
    return output_df
    
    
def setup_task(args, model, combined):
    """
    Merge the scenarios and utterances dataframes to create the vignettes_df for the expanded dataset.
    For literal semantics, we need all scenarios for all true states, not just the ones that match utterances.

    Args:
        args: Command line arguments
        model: Model object for generating outputs
        combined: Combined path for output directory

    Returns:
        output_df: DataFrame to store the results
    """

    scenarios_df = pd.read_csv(f"../task-data/politeness-vignettes-third-{args.vignette_scale}.csv")
    utterances_df = pd.read_csv(f"../llm-output/generated_utterances/{args.model_name}_generated_utterances.csv")

    if args.task == "literal_semantics":
        # For literal semantics, we need all scenarios for all BB items
        # and all utterances for each BB item
        print("Setting up literal semantics task...")
        
        # Get unique BB items from utterances
        utterance_bb_items = utterances_df['BB'].unique()
        print(f"BB items with utterances: {sorted(utterance_bb_items)}")
        
        # Filter scenarios to only include BB items that have utterances
        scenarios_df = scenarios_df[scenarios_df['BB'].isin(utterance_bb_items)]
        
        # Create a combined dataframe with all scenarios and utterances
        # We'll use this to create the cross-product of utterances × true_states for each BB
        vignettes_df = scenarios_df.copy()
        
        # Add utterance information (we'll create the cross-product in the prompt function)
        print(f"Scenarios available: {len(scenarios_df)}")
        print(f"Utterances available: {len(utterances_df)}")
        
    else:
        # For other tasks, use the original logic
        scenarios_df = scenarios_df[scenarios_df['vignette_id'].isin(utterances_df['vignette_id'])]
        utterances_df = pd.merge(utterances_df, scenarios_df, on=['true_state', 'vignette_id', 'framing', 'BB', 'SP', 'LS'], how='left')
        vignettes_df = utterances_df

    print(f"Final vignettes_df columns: {vignettes_df.columns}")
    print(f"Final vignettes_df shape: {vignettes_df.shape}")

    output_df = pd.DataFrame(columns=['vignette_id', 'model_name', 'temperature', 'task_version', 'framing', 'true_state', 'BB', 'given_utterance', 'prompt',  'option_order','model_answer', 'model_answer_coded', 'max_prob_answer', 'max_prob_answer_coded', 'normalized_probs', 'reordered_probs', 'utterance_order'])
    output_df = run_task(output_df, args, vignettes_df, model, combined)
    
    # Save JSON output
    save_output_json(output_df, args, combined)


def save_output_df(output_df, args, combined):
    """
    Save the output dataframe to a pickle file.
    """
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.vignette_scale}.pickle"
    output_path = Path(combined) / filename
        
    with output_path.open('wb') as handle:
        pickle.dump(output_df, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("Saved output to", output_path)

# for the models that return logits/logprobabilities; otherwise handled by analysis/process-llm-output.py
def save_output_json(output_df, args, combined):
    """
    Save json object in var: average of reordered probabilities for all framings and true states with respect to the canonical order
    """

    output_json = {}


    if args.task == "politeness":
        # For politeness task, create nested structure: model_BB -> true_state -> utterances with normalized probabilities
        # Structure: model_BB -> {1: {utterances}, 2: {utterances}, 3: {utterances}, 4: {utterances}, 5: {utterances}}

        # Group by model, BB, true_state, and utterance, then average log probabilities across scenarios
        utterance_logprobs = output_df.groupby(['model_name', 'BB', 'true_state', 'given_utterance'])['normalized_probs'].apply(
            lambda x: np.mean([probs[0] if probs else 0.0 for probs in x])
        ).reset_index()

        # Group by model, BB, and true_state to get all utterances for normalization within each true_state
        bb_state_groups = utterance_logprobs.groupby(['model_name', 'BB', 'true_state']).apply(
            lambda group: pd.Series({
                'utterances': group['given_utterance'].tolist(),
                'avg_logprobs': group['normalized_probs'].tolist()
            })
        ).reset_index()

        print(f"Grouped politeness data: {len(bb_state_groups)} model-BB-state groups")

        for index, row in bb_state_groups.iterrows():
            model_name = row['model_name']
            bb_item = row['BB']
            true_state = row['true_state']
            utterances = row['utterances']
            avg_logprobs = row['avg_logprobs']

            # Convert average log probabilities to probabilities and normalize within this true_state for this BB
            import math
            probs = [math.exp(lp) for lp in avg_logprobs]
            total_prob = sum(probs)
            if total_prob > 0:
                normalized_probs = [p / total_prob for p in probs]
            else:
                normalized_probs = [1.0 / len(probs)] * len(probs)  # Uniform if all zero

            # Create model+BB key
            model_bb_key = f"{model_name}_{bb_item}"

            # Initialize nested structure
            if model_bb_key not in output_json:
                output_json[model_bb_key] = {}

            if str(true_state) not in output_json[model_bb_key]:
                output_json[model_bb_key][str(true_state)] = {}

            # Map each utterance to its normalized probability for this true_state
            for utterance, norm_prob in zip(utterances, normalized_probs):
                # Clean utterance for use as key
                utterance_clean = utterance.strip().rstrip('.').lower()
                utterance_key = utterance_clean.replace(" ", "_").replace("'", "").replace(",", "")

                # Remove any other special characters that might cause JSON issues
                import re
                utterance_key = re.sub(r'[^\w_]', '', utterance_key)

                output_json[model_bb_key][str(true_state)][utterance_key] = norm_prob

        print(f"Created JSON with {len(output_json)} model-BB combinations")
        for key in list(output_json.keys())[:3]:  # Show first 3 as example
            print(f"  {key}: {len(output_json[key])} true states")
            for state in output_json[key]:
                print(f"    State {state}: {len(output_json[key][state])} utterances")



    elif args.task == "literal_semantics":
        # Create JSON structure matching the target format:
        # {
        #     "model_framing": {
        #         "state": [1, 2, 3, 4, 5],
        #         "utterance1": [prob_state1, prob_state2, prob_state3, prob_state4, prob_state5],
        #         "utterance2": [prob_state1, prob_state2, prob_state3, prob_state4, prob_state5],
        #         ...
        #     }
        # }

        # Group by model, framing, BB, and utterance to get probabilities across all true states
        grouped = output_df.groupby(['model_name', 'framing', 'BB', 'given_utterance']).apply(
            lambda group: pd.Series({
                'state_probs': {row['true_state']: row['normalized_probs'][0] if row['normalized_probs'] else 0.0
                               for _, row in group.iterrows()}
            })
        ).reset_index()

        print(f"Grouped literal semantics data: {len(grouped)} utterance groups")

        # Organize by model_framing
        for index, row in grouped.iterrows():
            model_name = row['model_name']
            framing = row['framing']
            bb_item = row['BB']
            given_utterance = row['given_utterance']
            state_probs = row['state_probs']

            # Create model_framing_BB key (grouped by BB item)
            model_framing_bb_key = f"{model_name}_{framing}_{bb_item}"

            # Initialize structure
            if model_framing_bb_key not in output_json:
                output_json[model_framing_bb_key] = {}
                # Add state array as first entry
                output_json[model_framing_bb_key]["state"] = [1, 2, 3, 4, 5]

            # Clean utterance for use as key
            utterance_clean = given_utterance.strip().rstrip('.').lower()
            utterance_key = utterance_clean.replace(" ", "_").replace("'", "").replace(",", "")

            # Remove any other special characters that might cause JSON issues
            import re
            utterance_key = re.sub(r'[^\w_]', '', utterance_key)

            # Create probability array for this utterance across all 5 states
            prob_array = []
            for state in [1, 2, 3, 4, 5]:
                prob = state_probs.get(state, 0.0)  # Default to 0.0 if state not found
                prob_array.append(prob)

            output_json[model_framing_bb_key][utterance_key] = prob_array

        print(f"Created JSON with {len(output_json)} model-framing-BB combinations")
        for key in list(output_json.keys())[:3]:  # Show first 3 as example
            utterance_count = len(output_json[key]) - 1  # Subtract 1 for the "state" entry
            print(f"  {key}: {utterance_count} utterances")

    

    # save the json object to a file
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.vignette_scale}.json"
    output_path = Path(combined) / filename

    with output_path.open('w') as handle:
        json.dump(output_json, handle, indent=4)

    print("Saved output to", output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Run experiments on LMs.")

    # file-related parameters
    parser.add_argument("--output_dir", type=str, default="../llm-output/", 
                        help="Directory for output data")
    parser.add_argument("--storage_dir", type=str, default="/n/holylabs/LABS/ullman_lab/Users/smurthy", help="Directory for storage")

     # Authentication
    parser.add_argument("--api_key", type=str,
                      help="API key for OpenAI, Anthropic, Deepseek, or Gemini")
    parser.add_argument("--hf_token", type=str, default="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",
                      help="HuggingFace token")
    
    # model-related parameters
    parser.add_argument("--model_type", type=str, choices=["api", "hf"], 
                      required=True, help="Type of model to use")
    parser.add_argument("--model_name", type=str, required=True, 
                      help="Specific model name (e.g., gpt-4, claude-3-sonnet, llama-7b)")
    parser.add_argument("--model_path", type=str,
                      help="Path to local model or HuggingFace model ID")
    parser.add_argument("--temperature", type=str,
                        default="default",
                        help="Temperature for generation")
    parser.add_argument("--batch_size", type=int, default=10,
                        help="Batch size for generation")

    # experiment-related parameters
    parser.add_argument("--task", type=str, choices=["politeness", "literal_semantics", 
                                                     "value_function"], 
                        required=True, help="Task to run")
    parser.add_argument("--task_version", type=str, default="mc",
                        help="Version of the task to run (only mc supported)")
    parser.add_argument("--vignette_scale", type=str, choices=["3hearts", "5stars"],
                        default="5stars", help="Scale for vignettes")
    parser.add_argument("--test_mode", action="store_true",
                        help="Run on first 10 prompts only for testing")
    parser.add_argument("--random_seed", type=int, default=42,
                        help="Random seed for option order randomization")

    args = parser.parse_args()

    # Validation
    if args.model_type == "api" and not args.api_key:
        parser.error(f"{args.model_type} requires an API key")
    if args.model_type == "hf":
        if not args.hf_token:
            parser.error(f"{args.model_type} requires a HuggingFace token")
        if not args.model_path:
            parser.error(f"{args.model_type} requires a model path")

    return args

def main():
    args = parse_args()

    model = Model(args.storage_dir, 
                  args.hf_token,
                  args.api_key,
                  args.batch_size)
    
    model.initialize_model(args.model_type, args.model_name, args.model_path)

    # add -expanded to model_type
    args.model_type = args.model_type + "-expanded"

    # if out directory does not exist, create it
    # join output path with task name and model_type
    combined = os.path.join(args.output_dir, args.task, args.model_type)
    os.makedirs(combined, exist_ok=True)
    
    # print model name and path
    print(f"Model type: {args.model_type}")
    print(f"Model name: {args.model_name}")
    print(f"Model path: {args.model_path}")
    print("Model loaded...")

    if args.task == "politeness":
        setup_task(args, model, combined)
    elif args.task == "literal_semantics":
        setup_task(args, model, combined)

if __name__ == "__main__":
    main()