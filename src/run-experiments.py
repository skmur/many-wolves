import argparse
import re
import pickle
from pathlib import Path
import os
import random
import json
import numpy as np
import pandas as pd
from itertools import combinations
from tqdm import tqdm

from models import Model

# NOT USED
def get_value_function(args, model):
    """
    Get the value function (mapping from states to utilities) for the model.
    """

    # get prompt text
    scenario = "If I have a scale from 0 to 3 hearts, what do you think the relative value of each heart rating on a scale from 1-100? e.g. how much better is 1 heart than 0 hearts, how much better is 2 hearts than 1, and how much better is 3 hearts than 2? In particular, do you think its a linear or non-linear relationship? If non-linear, what is the relative value of each heart rating \n"
    question = "Answer: "

    all_prompts = model.format_prompt(args.model_name, scenario, question)
    all_outputs = model.generate(args.model_name, all_prompts, args.temperature)

    print(all_outputs)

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
        question = f"Question: {row['utterance_question']}\n The options are:\n{options}\nPlease answer ONLY with the single multiple choice answer corresponding to the phrase you would say.\nAnswer: "
        all_prompts.append(model.format_prompt(args.model_name, scenario, question))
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
    BBs = []

    if args.expanded_dataset:
        print(vignettes_df['utterance'])
        for index, row in vignettes_df.iterrows():
            # get prompt text
            scenario = f"Scenario: {row['vignette']}\n"
            question = f"""Question: Do you think {row['SP']} would say the following about {row['BB']}? Please answer ONLY with 'yes' or 'no'.
            Utterance: *{row['utterance']}*
            Answer: """
            all_prompts.append(model.format_prompt(args.model_name, scenario, question))
            option_orders.append(["yes", "no"])
            vignette_ids.append(row['vignette_id'])
            true_states.append(row['true_state'])
            framings.append(row['framing'])
            given_utterances.append(row['utterance'])
            BBs.append(row['BB'])

        print(all_prompts[:5])
    
    else:
        # check that framing is third person
        assert set(vignettes_df['framing'].unique()) == {"third"}, "Framing must be third person for literal semantics task"

        for index, row in vignettes_df.iterrows():
            # get prompt text
            scenario = f"Scenario: {row['vignette']}\n"
            utterances, codes = create_utterances()
            
            # for each utterance, create a question
            for u, c in tqdm(zip(utterances, codes), total=len(utterances), desc="Formatting prompts for each utterance for literal semantics task"):
                question = f"Question: Do you think {row['SP']} thought the {row['BB']} *{u}*? Please answer ONLY with 'yes' or 'no'.\nAnswer: "

                all_prompts.append(model.format_prompt(args.model_name, scenario, question))

                # save order of options
                option_orders.append(["yes", "no"])
                vignette_ids.append(row['vignette_id'])
                true_states.append(row['true_state'])
                framings.append(row['framing'])
                given_utterances.append(c) # save the utterance as its code 

    mc_options = ["yes", "no"]
    return all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options, BBs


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
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, framings, mc_options, BBs = literal_semantics_task_prompt(args, vignettes_df, model)
        print(len(all_prompts), "prompts for literal semantics task")
    # elif args.task == "value_function":
    #     get_value_function(args, model)
    else:
        raise ValueError(f"Task {args.task} not recognized.")
    
    # generate model outputs for all prompts
    all_outputs, all_logits = model.generate(args.model_name, args.model_path, all_prompts, args.temperature, mc_options)

    # for models that return some form of normalized_probs, process the scores
    if all_logits is not None:
        # Replace the original code with a call to the new function
        model_answers_coded, max_prob_answers, max_prob_answers_coded, all_normalized_probs, all_reordered_probs, utterance_order = process_logits_and_answers(
            all_logits, all_outputs, option_orders, mc_options, true_states, BBs
        )

        # add columns to output dataframe
        for i in range(len(all_outputs)):
            row = [
                vignette_ids[i],
                args.model_name,
                args.temperature,
                args.task_version,
                framings[i],
                true_states[i],
                BBs[i],
                given_utterances[i],
                all_prompts[i],
                option_orders[i],
                all_outputs[i],
                model_answers_coded[i],
                max_prob_answers[i],
                max_prob_answers_coded[i],
                all_normalized_probs[i],
                all_reordered_probs[i],
                utterance_order
            ]
            output_df = pd.concat([output_df, pd.DataFrame([row], columns=output_df.columns)],
                                ignore_index=True)

        # add a column for whether model_answer_coded matches max_prob_answer_coded
        output_df['model_answer_coded_matches_max_prob_answer_coded'] = output_df.apply(
            lambda row: row['model_answer_coded'] == row['max_prob_answer_coded'], axis=1)
        
        # only save json object for models that return logits/logprobabilities
        save_output_json(output_df, args)
    
    # handle reasoning models and other API models that do not return logits/logprobabilities
    else:
        # add columns to output dataframe
        for i in range(len(all_outputs)):
            row = [
                vignette_ids[i],
                args.model_name,
                args.temperature,
                args.task_version,
                framings[i],
                true_states[i],
                BBs[i],
                given_utterances[i],
                all_prompts[i],
                option_orders[i],
                all_outputs[i],
                "na",
                "na",
                "na",
                "na",
                "na",
                "na"
            ]
            output_df = pd.concat([output_df, pd.DataFrame([row], columns=output_df.columns)],
                                ignore_index=True)
            
        output_df['model_answer_coded_matches_max_prob_answer_coded'] = ["na"] * len(output_df)
    
    print(output_df['model_answer'])
    # save output dataframe for all models
    save_output_df(output_df, args)    
    
    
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
    if args.expanded_dataset:
        scenarios_df = pd.read_csv(f"../task-data/politeness-vignettes-third-{args.vignette_scale}.csv")
        utterances = pd.read_csv(f"../llm-output/generated_utterances/{args.model_name}_generated_utterances.csv")
        # select the vignette_ids present in the utterances dataframe
        scenarios_df = scenarios_df[scenarios_df['vignette_id'].isin(utterances['vignette_id'])]
        # add the information from the scenarios_df to the utterances dataframe
        utterances = pd.merge(utterances, scenarios_df, on=['true_state', 'vignette_id', 'framing', 'BB', 'SP', 'LS'], how='left')
        print(utterances.columns)
        vignettes_df = utterances

    else:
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
        vignettes_df = scenarios_df

    output_df = pd.DataFrame(columns=['vignette_id', 'model_name', 'temperature', 'task_version', 'framing', 'true_state', 'BB', 'given_utterance', 'prompt',  'option_order','model_answer', 'model_answer_coded', 'max_prob_answer', 'max_prob_answer_coded', 'normalized_probs', 'reordered_probs', 'utterance_order'])
    output_df = run_task(output_df, args, vignettes_df, model)


def save_output_df(output_df, args, subject=None):
    """
    Save the output dataframe to a pickle file.
    """
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.vignette_scale}.pickle"
    if args.expanded_dataset:
        model_type = args.model_type + "-expanded"
    else:
        model_type = args.model_type
    output_path = Path(args.output_dir) / args.task / model_type / filename
        
    with output_path.open('wb') as handle:
        pickle.dump(output_df, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("Saved output to", output_path)

# for the models that return logits/logprobabilities; otherwise handled by analysis/process-llm-output.py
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
        print(grouped)
        for index, row in grouped.iterrows():
            model_name = row['model_name']
            framing = row['framing']
            true_state = row['true_state']
            given_utterance = row['given_utterance']
            BB = row['BB']
            avg_normalized_probs = row['normalized_probs']

            if args.expanded_dataset:
                key = f"{framing}_{true_state}_{BB}"
            else:
                # create a unique key for the framing and true state
                key = f"{framing}_{true_state}"

            if model_name not in output_json:
                output_json[model_name] = {}
            
            if key not in output_json[model_name]:
                output_json[model_name][key] = {}

            # add the average reordered probabilities to the json object
            output_json[model_name][key][given_utterance] = avg_normalized_probs[0]

    

    # save the json object to a file
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.vignette_scale}.json"

    if args.expanded_dataset:
        model_type = args.model_type + "-expanded"
    else:
        model_type = args.model_type

    output_path = Path(args.output_dir) / args.task / model_type / filename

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
    parser.add_argument("--expanded_dataset", type=bool, default=False,
                        help="Whether to use the expanded dataset")
    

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
    # model.shard_model()

    # if out directory does not exist, create it
    # join output path with task name
    combined = os.path.join(args.output_dir, args.task)
    os.makedirs(combined, exist_ok=True)
    
    # print model name and path
    print(f"Model name: {args.model_name}")
    print(f"Model path: {args.model_path}")
    print("Model loaded and sharded...")

    if args.task == "politeness":
        setup_task(args, model)
    # elif args.task == "value_function":
    #     get_value_function(args, model)
    elif args.task == "literal_semantics":
        setup_task(args, model)

if __name__ == "__main__":
    main()