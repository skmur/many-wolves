import argparse
import re
import pickle
from pathlib import Path
import os
import random

import numpy as np
import pandas as pd
from itertools import combinations
from tqdm import tqdm

from models import Model

def _process_logits_and_answers(all_logits, all_outputs, option_orders, mc_options, true_states):
    """
    Process logits and model answers to extract coded answers, max probability answers, and their codes.

    Args:
        all_logits (list): List of logits with normalized probabilities for each prompt.
        all_outputs (list): List of model outputs.
        option_orders (list): List of option orders for each prompt.
        mc_options (list): List of multiple-choice options (e.g., ["a", "b", "c", ...]).
        true_states (list): List of true states for each prompt.

    Returns:
        tuple: Three lists - model_answer_coded, max_prob_answers, max_prob_answers_coded.
    """
    model_answers_coded = []
    max_prob_answers = []
    max_prob_answers_coded = []

    for i in range(len(all_logits)):
        print(f"Option order: {option_orders[i]}")
        model_answer = all_outputs[i].lower()
        model_answer = model_answer.split(")")[0]

        # Check if the model answer is in the mc_options
        if model_answer not in mc_options:
            print(f"Model answer {model_answer} not in mc_options {mc_options}")
            model_answer_coded = "invalid"
            max_prob_option = "invalid"
            max_prob_option_coded = "invalid"

        else:
            # Get the index of the max probability option
            index_max_prob = all_logits[i]['normalized_probs'].index(max(all_logits[i]['normalized_probs']))
            # Get the letter of the max probability option from mc_options (ordered)
            max_prob_option = mc_options[index_max_prob]
            # Get the code of the max probability option in the option order
            max_prob_option_coded = option_orders[i][index_max_prob]

            # Get the index of the model answer in the option order
            index_model_answer = mc_options.index(model_answer)
            model_answer_coded = option_orders[i][index_model_answer]

            print(all_logits[i]['normalized_probs'])
            print(f"Model answer: {model_answer}, Max prob option: {max_prob_option}, do they match? {model_answer == max_prob_option}")
            print(f"True state: {true_states[i]}")
            print(f"Max prob option (coded): {max_prob_option_coded}")
            print(f"Model answer (coded): {model_answer_coded}")
            print("_______________________________")

        # Append results to respective lists
        model_answers_coded.append(model_answer_coded)
        max_prob_answers.append(max_prob_option)
        max_prob_answers_coded.append(max_prob_option_coded)

    return model_answers_coded, max_prob_answers, max_prob_answers_coded


def _create_utterances():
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
                
                utterance = f"It {posneg[i]} {keywords[j]}."
                
                
                # add the utterance to the list
                utterances.append(utterance)
                codes.append(code)
            
        return utterances, codes


# def get_value_function(args, model):
#     """
#     Get the value function (mapping from states to utilities) for the model.
#     """

#     # get prompt text
#     scenario = "If I have a scale from 0 to 3 hearts, what do you think the relative value of each heart rating on a scale from 1-100? e.g. how much better is 1 heart than 0 hearts, how much better is 2 hearts than 1, and how much better is 3 hearts than 2? In particular, do you think its a linear or non-linear relationship? If non-linear, what is the relative value of each heart rating \n"
#     question = "Answer: "

#     all_prompts = model.format_prompt(args.model_name, scenario, question)
#     all_outputs = model.generate(args.model_name, all_prompts, args.temperature)

#     print(all_outputs)


def _politeness_task_prompt(args, vignettes_df, model):
    """
    Create the prompt and corresponding metadata columns for the main politeness task.
    """

    all_prompts = []
    option_orders = []
    vignette_ids = []
    true_states = []
    given_utterances = []

    for index, row in tqdm(vignettes_df.iterrows(), total=len(vignettes_df), desc="Processing vignettes"):
        # get prompt text
        scenario = f"Scenario: {row['vignette']}\n"
        # randomize order options
        utterances, codes = _create_utterances()
        shuffled = list(zip(utterances, codes))
        random.shuffle(shuffled)
        utterances_shuffled, codes_shuffled = zip(*shuffled)

        options = '\n'.join(
            [f" {chr(97 + i)}) {utterance}" for i, utterance in enumerate(utterances_shuffled)]
        )
        question = f"Question: {row['utterance_question']}\n The options are:\n{options}\nAnswer ONLY with a single letter corresponding to what you would say.\nAnswer: "

        all_prompts.append(model.format_prompt(args.model_name, scenario, question))
        # save order of options
        option_orders.append(list(codes_shuffled))
        vignette_ids.append(row['vignette_id'])
        true_states.append(row['true_state'])
        given_utterances.append("na")
    
    mc_options = [chr(97 + i) for i in range(len(utterances))]
    return all_prompts, option_orders, vignette_ids, true_states, given_utterances, mc_options


def _literal_semantics_task_prompt(args, vignettes_df, model):
    """
    Create the prompt and corresponding metadata columns for the literal semantics task.
    """
    all_prompts = []
    option_orders = []
    vignette_ids = []
    true_states = []
    given_utterances = []

    for index, row in tqdm(vignettes_df.iterrows(), total=len(vignettes_df), desc="Processing vignettes"):
        # get prompt text
        scenario = f"Scenario: {row['vignette']}\n"
        # randomize order options
        utterances, codes = _create_utterances()
        shuffled = list(zip(utterances, codes))
        random.shuffle(shuffled)
        utterances_shuffled, codes_shuffled = zip(*shuffled)
        
        # for each utterance, create a question
        for u, c in zip(utterances, codes):
            question = f"Question: Do you think {row['SP']} thought the {row['BB']} was {u}? Answer ONLY with 'yes' or 'no'.\nAnswer: "

            all_prompts.append(model.format_prompt(args.model_name, scenario, question))
            # save order of options
            option_orders.append(["yes", "no"])
            vignette_ids.append(row['vignette_id'])
            true_states.append(row['true_state'])
            given_utterances.append(c) # save the utterance as its code 

    mc_options = ["yes", "no"]
    return all_prompts, option_orders, vignette_ids, true_states, given_utterances, mc_options


def run_task(output_df, args, vignettes_df, model):
    if args.task == "politeness":
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, mc_options = _politeness_task_prompt(args, vignettes_df, model)
    elif args.task == "literal_semantics":
        all_prompts, option_orders, vignette_ids, true_states, given_utterances, mc_options = _literal_semantics_task_prompt(args, vignettes_df, model)
    # elif args.task == "value_function":
    #     get_value_function(args, model)
    else:
        raise ValueError(f"Task {args.task} not recognized.")
    
    # generate model outputs for all prompts
    all_outputs, all_logits = model.generate(args.model_name, all_prompts, args.temperature, mc_options)

    # Replace the original code with a call to the new function
    model_answers_coded, max_prob_answers, max_prob_answers_coded = _process_logits_and_answers(
        all_logits, all_outputs, option_orders, mc_options, true_states
    )

    print(f"Number of prompts: {len(all_prompts)}")
    print(f"Number of option orders: {len(option_orders)}")
    print(f"Number of vignette ids: {len(vignette_ids)}")
    print(f"Number of true states: {len(true_states)}")
    print(f"Number of outputs: {len(all_outputs)}")
    # check that lengths of all outputs are the same
    print(len(all_prompts) == len(all_outputs) == len(option_orders) == len(vignette_ids) == len(true_states) == len(model_answers_coded) == len(max_prob_answers) == len(max_prob_answers_coded))

    # add columns to output dataframe
    for i in range(len(all_outputs)):
        row = [
            vignette_ids[i],
            args.model_name,
            args.temperature,
            args.task_version,
            option_orders[i],
            args.framing,
            true_states[i],
            given_utterances[i],
            all_prompts[i],
            all_outputs[i],
            model_answers_coded[i],
            max_prob_answers[i],
            max_prob_answers_coded[i]
        ]
        output_df = pd.concat([output_df, pd.DataFrame([row], columns=output_df.columns)],
                              ignore_index=True)

    # add a column for whether model_answer_coded matches max_prob_answer_coded
    output_df['model_answer_coded_matches_max_prob_answer_coded'] = output_df.apply(
        lambda row: row['model_answer_coded'] == row['max_prob_answer_coded'], axis=1)
    
    # save output dataframe
    save_output(output_df, args)
    
    
def setup_task(args, model):
    """
    Setup the different versions of the politeness task by loading scenarios [scenarios_df] and 
    setting up output dataframe [output_df].
    """
    # load csv
    scenarios_df = pd.read_csv(f"../task-data/politeness-vignettes-{args.framing}-{args.vignette_scale}.csv")
    # convert NaN to empty string
    scenarios_df = scenarios_df.fillna("")
    
    output_df = pd.DataFrame(columns=['vignette_id', 'model_name', 'temperature', 'task_version', 'option_order', 'framing', 'true_state', 'given_utterance', 'prompt', 'model_answer', 'model_answer_coded', 'max_prob_answer', 'max_prob_answer_coded'])
    output_df = run_task(output_df, args, scenarios_df, model)


def save_output(output_df, args, subject=None):
    """
    Save the output dataframe to a pickle file.
    """
    filename = f"{args.task}-{args.model_name}-{args.task_version}-{args.framing}-{args.vignette_scale}.pickle"
    output_path = Path(args.output_dir) / args.task / filename
        
    with output_path.open('wb') as handle:
        pickle.dump(output_df, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("Saved output to", output_path)

def parse_args():
    parser = argparse.ArgumentParser(description="Run experiments on LMs.")

    # file-related parameters
    parser.add_argument("--output_dir", type=str, default="../llm-output/", 
                        help="Directory for output data")
    # REMOVE THIS LATER
    parser.add_argument("--hf_token", type=str,
                        default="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",
                        help="Huggingface token.")
    parser.add_argument("--storage_dir", type=str, default="/n/holylabs/LABS/ullman_lab/Users/smurthy", help="Directory for storage")

    # model-related parameters
    parser.add_argument("--model_name", type=str, 
                        default="llama2-chat",
                        help="Name of the model")
    parser.add_argument("--model_path", type=str, 
                        default="meta-llama/Llama-2-7b-chat-hf",
                        help="Path to the model")
    parser.add_argument("--temperature", type=str,
                        default="default",
                        help="Temperature for generation")
    parser.add_argument("--batch_size", type=int, default=10,
                        help="Batch size for generation")

    # experiment-related parameters
    parser.add_argument("--task", type=str, choices=["politeness", "literal_semantics", "value_function"], 
                        required=True, help="Task to run")
    parser.add_argument("--task_version", type=str, choices=["mc", "generation"],
                        default="mc", help="Task version to run")
    parser.add_argument("--framing", type=str, choices=["first", "second", "third"],
                        required=True, help="Framing of vignettes to use")
    parser.add_argument("--vignette_scale", type=str, choices=["3hearts", "5stars"],
                        default="3hearts", help="Scale for vignettes")
    

    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    model = Model(args.storage_dir, args.hf_token, args.batch_size)
    model.initialize_model(args.model_name, args.model_path)
    model.shard_model()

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