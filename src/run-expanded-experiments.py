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
    Placeholder for politeness task prompt - not implemented for expanded experiments.
    """
    raise NotImplementedError("Politeness task not implemented for expanded experiments")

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
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options = politeness_task_prompt(args, vignettes_df, model)
        BBs = None
        option_mappings = None
        all_outputs, all_logits = model.generate(args.model_name, args.model_path, all_prompts, args.temperature, mc_options)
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
        if args.task == "literal_semantics":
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
        # create a json object with the following structure:
        # {
        #     "model_name": {
        #         "framing_true_state": {
        #             "utterance_order[0]": avg_reordered_probs[0],
        #             "utterance_order[1]": avg_reordered_probs[1],
        #             ...
        #         }
        #     }
        # }

        # group output by framing, and true_state and average over reordered_probs
        grouped = output_df.groupby(['model_name', 'framing', 'true_state'])['reordered_probs'].apply(lambda x: np.mean(np.array(x.tolist()), axis=0)).reset_index()
        # get the canonical order
        utterance_order = output_df['utterance_order'].iloc[0]  

        for index, row in grouped.iterrows():
            model_name = row['model_name']
            framing = row['framing']
            true_state = row['true_state']
            avg_reordered_probs = row['reordered_probs']

            # create a unique key for the framing and true state
            framing_true_state = f"{framing}_{true_state}"

            if model_name not in output_json:
                output_json[model_name] = {}
            
            if framing_true_state not in output_json[model_name]:
                output_json[model_name][framing_true_state] = {}

            # add the average reordered probabilities to the json object
            for i, prob in enumerate(avg_reordered_probs):
                output_json[model_name][framing_true_state][utterance_order[i]] = prob



    elif args.task == "literal_semantics":
        # create a json object with the following structure:
        # {
        #     "model_name": {
        #         "framing_true_state_BB": {
        #             "given_utterance": avg_normalized_probs[0], # proportion of yes for each utterance
        #             "given_utterance": avg_normalized_probs[0],
        #         }
        #     }
        # }

        grouped = output_df.groupby(['model_name', 'framing', 'true_state', 'BB', 'given_utterance'])['normalized_probs'].apply(lambda x: np.mean(np.array(x.tolist()), axis=0)).reset_index()
        print(grouped)
        for index, row in grouped.iterrows():
            model_name = row['model_name']
            framing = row['framing']
            true_state = row['true_state']
            BB = row['BB']
            given_utterance = row['given_utterance']
            avg_normalized_probs = row['normalized_probs']

            # create a unique key for the framing, true state, and BB
            key = f"{framing}_{true_state}_{BB}"

            if model_name not in output_json:
                output_json[model_name] = {}
            
            if key not in output_json[model_name]:
                output_json[model_name][key] = {}

            # add the average normalized probabilities to the json object
            # avg_normalized_probs[0] is the probability of "yes"
            output_json[model_name][key][given_utterance] = avg_normalized_probs[0]

    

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