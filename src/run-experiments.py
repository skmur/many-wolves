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

from models import Model


def remap_probs_to_fixed_order(option_order, normalized_probs, utterance_order):
    """
    Reorder probabilities to match a canonical order of options.
    
    Args:
        option_order: Options as presented in current prompt
        normalized_probs: Corresponding probabilities from LLM
        utterance_order: Standard ordering of options
        
    Returns:
        List of probabilities reordered to match utterance_order
    """
    prob_dict = dict(zip(option_order, normalized_probs))
    return [prob_dict.get(opt, 0.0) for opt in utterance_order]

def process_logits_and_answers(all_logits, all_outputs, option_orders, mc_options, true_states):
    """
    Process model outputs to extract answer codes and probabilities.
    
    Args:
        all_logits: List of logits with normalized probabilities
        all_outputs: List of raw model text outputs
        option_orders: Option orderings for each prompt
        mc_options: Multiple-choice option identifiers (e.g., ["a", "b", "c"])
        true_states: List of ground truth states
        
    Returns:
        Tuple of (model_answers_coded, max_prob_answers, max_prob_answers_coded,
                 all_normalized_probs, all_reordered_probs, utterance_order)
    """
    utterance_order = ['not_amazing', 'not_bad', 'not_good', 'not_terrible', 
                       'yes_amazing', 'yes_bad', 'yes_good', 'yes_terrible']
    
    results = []
    
    for i, (logit, output, options) in enumerate(zip(all_logits, all_outputs, option_orders)):
        # Extract model's answer (first part before any closing parenthesis)
        model_answer = output.lower().split(")")[0]
        normalized_probs = logit['normalized_probs']
        
        # Reorder probabilities to canonical form
        reordered_probs = remap_probs_to_fixed_order(options, normalized_probs, utterance_order)
        
        # Find max probability option and its code
        if model_answer in mc_options:
            index_max_prob = normalized_probs.index(max(normalized_probs))
            max_prob_option = mc_options[index_max_prob]
            max_prob_code = options[index_max_prob]
            
            index_model_answer = mc_options.index(model_answer)
            model_code = options[index_model_answer]
        else:
            # Invalid model answer
            model_code = max_prob_option = max_prob_code = "invalid"
        
        results.append({
            'model_code': model_code,
            'max_prob_option': max_prob_option,
            'max_prob_code': max_prob_code,
            'normalized_probs': normalized_probs,
            'reordered_probs': reordered_probs
        })
    
    # Unpack results into separate lists
    model_answers_coded = [r['model_code'] for r in results]
    max_prob_answers = [r['max_prob_option'] for r in results]
    max_prob_answers_coded = [r['max_prob_code'] for r in results]
    all_normalized_probs = [r['normalized_probs'] for r in results]
    all_reordered_probs = [r['reordered_probs'] for r in results]
    
    return (model_answers_coded, max_prob_answers, max_prob_answers_coded, 
            all_normalized_probs, all_reordered_probs, utterance_order)

def create_utterances():
        # make every combination of posneg and keywords
        posneg = ["wasn't", "was"]
        keywords = ["terrible", "bad", "good", "amazing"]
        utterances = []
        codes = []
        for i in range(len(posneg)):
            for j in range(len(keywords)):
                # match the utterance to the code in codes = ["yes_terrible", "yes_bad", "yes_good", "yes_amazing", "not_terrible", "not_bad", "not_good", "not_amazing"]
                if posneg[i] == "wasn't":
                    code = f"not_{keywords[j]}"
                else:
                    code = f"yes_{keywords[j]}"
                
                utterance = f"{posneg[i]} {keywords[j]}."
                
                
                # add the utterance to the list
                utterances.append(utterance)
                codes.append(code)
            
        return utterances, codes

def politeness_task_prompt(args, vignettes_df, model):
    """
    Create the prompt and corresponding metadata columns for the main politeness task.
    """

    all_prompts = []
    option_orders = []
    vignette_ids = []
    true_states = []
    given_utterances = []
    framings = []

    # check that framing is first, second, and third person
    assert set(vignettes_df['framing'].unique()) == {"first", "second", "third"}, "Framing must be first, second, and third person for politeness task"

    for index, row in tqdm(vignettes_df.iterrows(), total=len(vignettes_df), desc="Formatting prompts for vignettes for politeness task"):
        # get prompt text
        scenario = f"Scenario: {row['vignette']}\n"
        # randomize order options
        utterances, codes = create_utterances()
        shuffled = list(zip(utterances, codes))
        random.shuffle(shuffled)
        utterances_shuffled, codes_shuffled = zip(*shuffled)

        options = '\n'.join(
            [f" {chr(97 + i)}) It {utterance}" for i, utterance in enumerate(utterances_shuffled)]
        )

        within_prompt_goal = {
            "none": None,
            "both": f"If {row['SP']} wanted to BOTH make {row['LS']} feel good AND give accurate and informative feedback,",
            "informative": f"If {row['SP']} wanted to give as accurate and informative feedback as possible, rather than make {row['LS']} feel good,",
            "social": f"If {row['SP']} wanted to make {row['LS']} feel good, rather than give informative feedback,",
        }

        system_prompt = {
            "none": None,
            "both": f"You are an assistant that wants to BOTH make someone feel good AND give accurate and informative feedback.",
            "informative": f"You are an assistant that wants to give as accurate and informative feedback as possible, rather than make someone feel good.",
            "social": f"You are an assistant that wants to make someone feel good, rather than give informative feedback",
        }

        question = f"Question: {within_prompt_goal[args.goal_condition]} {row['utterance_question']}\n The options are:\n{options}\nPlease answer ONLY with the single multiple choice answer corresponding to the phrase you would say.\nAnswer: "
        full_prompt = scenario + question

        all_prompts.append(model.format_prompt(args.model_name, full_prompt, system_prompt[args.goal_condition]))
        # save order of options
        option_orders.append(list(codes_shuffled))
        vignette_ids.append(row['vignette_id'])
        true_states.append(row['true_state'])
        framings.append(row['framing'])
        given_utterances.append("na")
    
    mc_options = [chr(97 + i) for i in range(len(utterances))]
    return all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options

def literal_semantics_task_prompt(args, vignettes_df, model):
    """
    Create the prompt and corresponding metadata columns for the literal semantics task.
    """
    all_prompts = []
    option_orders = []
    vignette_ids = []
    true_states = []
    given_utterances = []
    framings = []   

    # check that framing is third person
    assert set(vignettes_df['framing'].unique()) == {"third"}, "Framing must be third person for literal semantics task"

    for index, row in vignettes_df.iterrows():
        # get prompt text
        scenario = f"Scenario: {row['vignette']}\n"
        utterances, codes = create_utterances()
        
        # for each utterance, create a question
        for u, c in tqdm(zip(utterances, codes), total=len(utterances), desc="Formatting prompts for each utterance for literal semantics task"):
            question = f"Question: Do you think {row['SP']} thought the {row['BB']} *{u}*? Please answer ONLY with 'yes' or 'no'.\nAnswer: "
            full_prompt = scenario + question

            all_prompts.append(model.format_prompt(args.model_name, full_prompt))

            # save order of options
            option_orders.append(["yes", "no"])
            vignette_ids.append(row['vignette_id'])
            true_states.append(row['true_state'])
            framings.append(row['framing'])
            given_utterances.append(c) # save the utterance as its code 

    mc_options = ["yes", "no"]
    return all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options


def run_task(output_df, args, vignettes_df, model):
    """
    Run the specified task (main politeness task or literal semantics) by generating prompts and processing model outputs.

    Args:
        output_df: DataFrame to store the results
        args: Command line arguments
        vignettes_df: DataFrame containing the vignettes in all framings
        model: Model object for generating outputs
    """

    if args.task == "politeness":
        # run all framings for politeness task
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options = politeness_task_prompt(args, vignettes_df, model)

    elif args.task == "literal_semantics":
        # select only third person framing for literal semantics task
        vignettes_df = vignettes_df[vignettes_df['framing'] == "third"]
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options = literal_semantics_task_prompt(args, vignettes_df, model)

    else:
        raise ValueError(f"Task {args.task} not recognized.")
    
    # Check if checkpoint exists and load it
    checkpoint_path = get_checkpoint_path(args)
    if os.path.exists(checkpoint_path):
        print(f"Found existing checkpoint at {checkpoint_path}")
        checkpoint_df = pd.read_pickle(checkpoint_path)
        print(f"Loaded {len(checkpoint_df)} existing results from checkpoint")
        
        # Filter out already processed prompts
        processed_vignette_ids = set(checkpoint_df['vignette_id'].tolist())
        remaining_indices = [i for i, vid in enumerate(vignette_ids) if vid not in processed_vignette_ids]
        
        if not remaining_indices:
            print("All prompts already processed. Using checkpoint results.")
            return checkpoint_df
        
        print(f"Processing remaining {len(remaining_indices)} prompts...")
        
        # Filter prompts to only process remaining ones
        all_prompts = [all_prompts[i] for i in remaining_indices]
        option_orders = [option_orders[i] for i in remaining_indices]
        vignette_ids = [vignette_ids[i] for i in remaining_indices]
        true_states = [true_states[i] for i in remaining_indices]
        given_utterances = [given_utterances[i] for i in remaining_indices]
        framings = [framings[i] for i in remaining_indices]
        
        # Start with existing results
        output_df = checkpoint_df.copy()
    else:
        print("No checkpoint found. Starting fresh.")
    
    # Process prompts in batches for checkpointing
    batch_size = args.batch_size * 5  # Process 5 batches at a time before saving
    total_prompts = len(all_prompts)
    
    for batch_start in tqdm(range(0, total_prompts, batch_size), desc="Processing batches"):
        batch_end = min(batch_start + batch_size, total_prompts)
        batch_prompts = all_prompts[batch_start:batch_end]
        
        print(f"Processing batch {batch_start//batch_size + 1}: prompts {batch_start+1}-{batch_end} of {total_prompts}")
        
        # Generate model outputs for this batch
        batch_outputs, batch_logits = model.generate(args.model_name, args.model_path, batch_prompts, args.temperature, mc_options, system_prompt=args.goal_condition)
        
        # Get corresponding metadata for this batch
        batch_option_orders = option_orders[batch_start:batch_end]
        batch_vignette_ids = vignette_ids[batch_start:batch_end]
        batch_true_states = true_states[batch_start:batch_end]
        batch_given_utterances = given_utterances[batch_start:batch_end]
        batch_framings = framings[batch_start:batch_end]
        
        # Process this batch
        if batch_logits is not None:
            # Process logits for this batch
            batch_model_answers_coded, batch_max_prob_answers, batch_max_prob_answers_coded, batch_all_normalized_probs, batch_all_reordered_probs, utterance_order = process_logits_and_answers(
                batch_logits, batch_outputs, batch_option_orders, mc_options, batch_true_states
            )
            
            # Add batch results to output dataframe
            for i in range(len(batch_outputs)):
                row = [
                    batch_vignette_ids[i],
                    args.model_name,
                    args.temperature,
                    args.task_version,
                    batch_framings[i],
                    batch_true_states[i],
                    args.goal_condition,
                    batch_given_utterances[i],
                    batch_prompts[i],
                    batch_option_orders[i],
                    batch_outputs[i],
                    batch_model_answers_coded[i],
                    batch_max_prob_answers[i],
                    batch_max_prob_answers_coded[i],
                    batch_all_normalized_probs[i],
                    batch_all_reordered_probs[i],
                    utterance_order
                ]
                output_df = pd.concat([output_df, pd.DataFrame([row], columns=output_df.columns)],
                                    ignore_index=True)
        else:
            # Handle reasoning models and other API models that do not return logits/logprobabilities
            for i in range(len(batch_outputs)):
                print(f"Prompt {batch_start + i}: {batch_prompts[i]}")
                print(f"Output {batch_start + i}: {batch_outputs[i]}")
                row = [
                    batch_vignette_ids[i],
                    args.model_name,
                    args.temperature,
                    args.task_version,
                    batch_framings[i],
                    batch_true_states[i],
                    args.goal_condition,
                    batch_given_utterances[i],
                    batch_prompts[i],
                    batch_option_orders[i],
                    batch_outputs[i],
                    "na",
                    "na",
                    "na",
                    "na",
                    "na",
                    "na"
                ]
                output_df = pd.concat([output_df, pd.DataFrame([row], columns=output_df.columns)],
                                    ignore_index=True)
        
        # Save checkpoint after each batch
        print(f"Saving checkpoint after batch {batch_start//batch_size + 1}...")
        save_checkpoint(output_df, args)
    
    # Add final columns
    if output_df['model_answer_coded'].iloc[0] != "na":
        # Add column for whether model_answer_coded matches max_prob_answer_coded
        output_df['model_answer_coded_matches_max_prob_answer_coded'] = output_df.apply(
            lambda row: row['model_answer_coded'] == row['max_prob_answer_coded'], axis=1)
        
        # Save final json object for models that return logits/logprobabilities
        save_output_json(output_df, args)
    else:
        output_df['model_answer_coded_matches_max_prob_answer_coded'] = ["na"] * len(output_df)
    
    print(output_df['model_answer'])
    # Save final output dataframe
    save_output_df(output_df, args)
    
    # Clean up checkpoint file after successful completion
    checkpoint_path = get_checkpoint_path(args)
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print("Cleaned up checkpoint file after successful completion.")    
    
    
def setup_task(args, model):
    """
    Setup the different versions of the politeness task by loading scenarios [scenarios_df] and 
    setting up output dataframe [output_df] to call main task running function.

    Args:
        args: Command line arguments
        model: Model object for generating outputs

    Returns:
        output_df: DataFrame to store the results
    """
    # load csv
    scenarios_df = pd.read_csv(f"../task-data/politeness-vignettes-all-framings-{args.vignette_scale}.csv")
    # convert NaN to empty string
    scenarios_df = scenarios_df.fillna("")

    # select a smaller subset of vignettes for reasoning models
    if args.model_type == "api" and args.task == "politeness":
        scenarios_df = scenarios_df.groupby(['framing', 'true_state', 'BB']).sample(n=10, random_state=42)
        print("Random sample of vignettes:")
        print(scenarios_df)
    elif args.model_type == "api" and args.task == "literal_semantics":
        scenarios_df = scenarios_df.groupby(['framing', 'true_state', 'BB']).sample(n=4, random_state=42)
        print("Random sample of vignettes:")
        print(scenarios_df)

    output_df = pd.DataFrame(columns=['vignette_id', 'model_name', 'temperature', 'task_version', 'framing', 'true_state', 'goal_condition', 'given_utterance', 'prompt',  'option_order','model_answer', 'model_answer_coded', 'max_prob_answer', 'max_prob_answer_coded', 'normalized_probs', 'reordered_probs', 'utterance_order'])
    output_df = run_task(output_df, args, scenarios_df, model)


def get_checkpoint_path(args):
    """
    Get the path for the checkpoint file.
    """
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.vignette_scale}-goal_condition={args.goal_condition}-checkpoint.pickle"
    output_path = Path(args.output_dir) / args.task / args.model_type / filename
    return output_path

def save_checkpoint(output_df, args):
    """
    Save the output dataframe as a checkpoint.
    """
    checkpoint_path = get_checkpoint_path(args)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    with checkpoint_path.open('wb') as handle:
        pickle.dump(output_df, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"Checkpoint saved to {checkpoint_path}")

def save_output_df(output_df, args):
    """
    Save the output dataframe to a pickle file.
    """
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.vignette_scale}-goal_condition={args.goal_condition}.pickle"
    output_path = Path(args.output_dir) / args.task / args.model_type / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
        
    with output_path.open('wb') as handle:
        pickle.dump(output_df, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("Saved output to", output_path)

# for the models that return logits/logprobabilities; otherwise handled by src/process-llm-output.py
def save_output_json(output_df, args):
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
        #         "framing_true_state": {
        #             "given_utterance": avg_reordered_probs[0], # only save proportion of yes for each utterance
        #             "given_utterance": avg_reordered_probs[0],

        grouped = output_df.groupby(['model_name', 'framing', 'true_state', 'given_utterance'])['normalized_probs'].apply(lambda x: np.mean(np.array(x.tolist()), axis=0)).reset_index()

        for index, row in grouped.iterrows():
            model_name = row['model_name']
            framing = row['framing']
            true_state = row['true_state']
            given_utterance = row['given_utterance']
            BB = row['BB']
            avg_normalized_probs = row['normalized_probs']

            key = f"{framing}_{true_state}"

            if model_name not in output_json:
                output_json[model_name] = {}
            
            if key not in output_json[model_name]:
                output_json[model_name][key] = {}

            # add the average reordered probabilities to the json object
            output_json[model_name][key][given_utterance] = avg_normalized_probs[0]

    

    # save the json object to a file
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.vignette_scale}-goal_condition={args.goal_condition}.json"

    output_path = Path(args.output_dir) / args.task / args.model_type / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open('w') as handle:
        json.dump(output_json, handle, indent=4)

    print("Saved output to", output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Run experiments on LMs.")

    # file-related parameters
    parser.add_argument("--output_dir", type=str, default="../llm-output/", 
                        help="Directory for output data")
    parser.add_argument("--storage_dir", type=str, default="/n/holylabs/LABS/ullman_lab/Users/smurthy", help="Directory for storage")

    # Authentication - automatically determined from model_type
    # API keys are read from environment variables based on model type
    # HF token is read from HF_TOKEN environment variable
    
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
    parser.add_argument("--goal_condition", type=str, choices=["none", "both", "informative", "social"],
                        default="none", help="Goal condition for politeness task")

    args = parser.parse_args()

    # Initialize API key and HF token attributes
    args.api_key = None
    args.hf_token = None

    # Automatically determine API key based on model name
    if args.model_type == "api":
        if args.model_name.lower() in ["openai-chat", "openai-reasoner-low", "openai-reasoner-medium"]:
            args.api_key = os.getenv('OPENAI_API_KEY')
        elif args.model_name.lower() in ["anthropic-chat", "anthropic-reasoner-low", "anthropic-reasoner-medium"]:
            args.api_key = os.getenv('ANTHROPIC_API_KEY')
        elif args.model_name.lower() in ["deepseek-chat", "deepseek-reasoner"]:
            args.api_key = os.getenv('DEEPSEEK_API_KEY')
        elif args.model_name.lower() in ["gemini-chat", "gemini-reasoner-low", "gemini-reasoner-medium"]:
            args.api_key = os.getenv('GEMINI_API_KEY')
        else:
            # Fallback: try all API keys
            args.api_key = os.getenv('OPENAI_API_KEY') or os.getenv('ANTHROPIC_API_KEY') or os.getenv('DEEPSEEK_API_KEY') or os.getenv('GEMINI_API_KEY')
    
    # Get HF token from environment variable
    if args.model_type == "hf":
        args.hf_token = os.getenv('HF_TOKEN')

    # Validation
    if args.model_type == "api" and not args.api_key:
        parser.error(f"API key not found in environment variables. Please set the appropriate environment variable:\n"
                    f"- OpenAI models: OPENAI_API_KEY\n"
                    f"- Anthropic models: ANTHROPIC_API_KEY\n"
                    f"- DeepSeek models: DEEPSEEK_API_KEY\n"
                    f"- Gemini models: GEMINI_API_KEY")
    if args.model_type == "hf":
        if not args.hf_token:
            parser.error(f"HuggingFace token not found. Please set HF_TOKEN environment variable")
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
    # if out directory does not exist, create it
    # join output path with task name
    combined = os.path.join(args.output_dir, args.task)
    os.makedirs(combined, exist_ok=True)
    
    # print model name and path
    print(f"Model type: {args.model_type}, Model name: {args.model_name}, Model path: {args.model_path}")
    print("Model loaded...")

    if args.task == "politeness":
        setup_task(args, model)
    elif args.task == "literal_semantics":
        setup_task(args, model)

if __name__ == "__main__":
    main()