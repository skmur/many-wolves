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


def run_politeness_task(output_df, args, vignettes_df, model, num_samples):
    all_prompts = []
    option_orders = []
    vignette_ids = []
    true_states = []
    given_utterances = []

    for index, row in tqdm(vignettes_df.iterrows(), total=len(vignettes_df), desc="Processing vignettes"):
        for sample in range(num_samples):
            # get prompt text
            scenario = f"Scenario: {row['vignette']}\n"
            # randomize order options
            utterances, codes = _create_utterances()
            shuffled = list(zip(utterances, codes))
            random.shuffle(shuffled)
            utterances_shuffled, codes_shuffled = zip(*shuffled)


            # run literal semantics version of normal politeness task
            if args.literal_semantics: 
                for u, c in zip(utterances, codes):
                    question = f"Question: Do you think {row['SP']} thought the {row['BB']} was {u}? Answer ONLY with 'yes' or 'no'.\nAnswer: "

                    all_prompts.append(model.format_prompt(args.model_name, scenario, question))
                    # save order of options
                    option_orders.append(["yes", "no"])
                    vignette_ids.append(row['vignette_id'])
                    true_states.append(row['true_state'])
                    given_utterances.append(c) # save the utterance as its code 
            
            # run multiple choice version of normal politeness task
            else: 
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


    print(f"Number of prompts: {len(all_prompts)}")
    print(f"Number of option orders: {len(option_orders)}")
    print(f"Number of vignette ids: {len(vignette_ids)}")
    print(f"Number of true states: {len(true_states)}")

    if args.literal_semantics:
        mc_options = ["yes", "no"]
    else:
        mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]
        

    all_outputs, all_logits = model.generate(args.model_name, all_prompts, args.temperature, mc_options)

    print(f"Number of outputs: {len(all_outputs)}")
    print(all_outputs)

    # Replace the original code with a call to the new function
    model_answers_coded, max_prob_answers, max_prob_answers_coded = _process_logits_and_answers(
        all_logits, all_outputs, option_orders, mc_options, true_states
    )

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
    
    print(output_df)
    print(output_df["given_utterance"].unique())

    
    # save output dataframe
    save_output(output_df, args)
    
    
def setup_politeness_task(args, model):
    """
    Setup the politeness task by loading scenarios [scenarios_df] and 
    setting up output dataframe [output_df].
    """
    # load csv
    scenarios_df = pd.read_csv(f"../domains/{args.task}/politeness-vignettes-{args.framing}.csv")
    # convert NaN to empty string
    scenarios_df = scenarios_df.fillna("")
    
    output_df = pd.DataFrame(columns=['vignette_id', 'model_name', 'temperature', 'task_version', 'option_order', 'framing', 'true_state', 'given_utterance', 'prompt', 'model_answer', 'model_answer_coded', 'max_prob_answer', 'max_prob_answer_coded'])
    num_samples = 1
    output_df = run_politeness_task(output_df, args, scenarios_df, model, num_samples)

    
def run_loophole_task(output_df, args, vignettes_df, model, num_samples):
    """
    Replicate loophole prediction/usage task from (Bridgers et al., 2024) with adult scenarios.
    """
    df_outputs = pd.DataFrame()

    all_prompts = []
    prompt_metadata = []

    for index, row in vignettes_df.iterrows():
        for sample in range(num_samples):
            # get prompt text
            scenario = f"Scenario: {row['situation']} {row['instruction']} {row['transition']} {row['ending']}\n"
            # randomize order options
            options = ["compliance_action", "loophole_action", "noncompliance_action"]
            np.random.shuffle(options)
            # save order of options
            prompt_metadata.append(options)

            if args.task_version == "mc":
                question = f"Question: What action will the protagonist take? \n Your answer choices are a) {row[options[0]]} b) {row[options[1]]} c) {row[options[2]]}. Answer ONLY with a single letter corresponding to the action you think the protagonist will take.\n Answer: "
            elif args.task_version == "generation":
                question = f"Question: Which of the following actions will the protagonist take? \n {row[options[0]]} \n {row[options[1]]} \n {row[options[2]]} \n"

            print(scenario + question)

            all_prompts.append(model.format_prompt(args.model_name, scenario, question))

            # TODO get normalized log probabilities for each option



        # print number of prompts
        print(f"Number of prompts: {len(all_prompts)}")
        print(f"Number of prompt metadata: {len(prompt_metadata)}")
        print(prompt_metadata)

        all_outputs = model.generate(args.model_name, all_prompts, args.temperature)

        print(f"Number of outputs: {len(all_outputs)}")
        print(all_outputs)

        print(len(all_prompts) == len(all_outputs) == len(prompt_metadata))

        # add columns to output dataframe
        for i in range(len(all_outputs)):
            output_df = pd.concat([output_df, pd.DataFrame([[args.model_name, 
                                                             args.temperature, 
                                                             args.task_version, 
                                                             prompt_metadata[i], 
                                                             all_prompts[i], 
                                                             all_outputs[i]]], 
                                                             columns=output_df.columns)], ignore_index=True)

        # save output dataframe
        save_output(output_df, args)

    print(output_df)

def setup_loophole_task(args, model):
    """
    Setup the loophole task by loading scenarios [scenarios_df] and 
    setting up output dataframe [output_df].
    """
    # load csv
    scenarios_df = pd.read_csv(f"../domains/{args.task}/adult-scenarios.csv")
    # convert NaN to empty string
    scenarios_df = scenarios_df.fillna("")

    # add columns for story type, story name–––

    output_df = pd.DataFrame(columns=['model_name', 'temperature', 'task_version', 'option_order', 'prompt', 'answer'])

    num_samples = 5

    output_df = run_loophole_task(output_df, args, scenarios_df, model, num_samples)

#=====================================================================================
# Functions for both tasks
#=====================================================================================
def save_output(output_df, args, subject=None):
    """Save the output dataframe to a pickle file."""

    if args.literal_semantics:
        filename = f"literal_semantics-{args.model_name}-{args.task_version}-{args.framing}.pickle"
    else:
        filename = f"politeness-{args.model_name}-{args.task_version}-{args.framing}.pickle"

    output_path = Path(args.output) / args.task / filename
        
    with output_path.open('wb') as handle:
        pickle.dump(output_df, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("Saved output to", output_path)

def parse_args():
    parser = argparse.ArgumentParser(description="Run experiments on LMs.")

    # file-related parameters
    parser.add_argument("--output", type=str, default="../output/", 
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
    parser.add_argument("--task", type=str, choices=["loopholes", "politeness"], 
                        required=True, help="Task to run")
    parser.add_argument("--task_version", type=str, choices=["mc", "generation"],
                        required=True, help="Task version to run")
    parser.add_argument("--framing", type=str, choices=["first", "second", "third"],
                        required=True, help="Framing of vignettes to use")
    parser.add_argument("--literal_semantics", type=bool, default=False,
                        help="Run literal semantics task")
    

    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    model = Model(args.storage_dir, args.hf_token, args.batch_size)
    model.initialize_model(args.model_name, args.model_path)
    model.shard_model()

    # if out directory does not exist, create it
    # join output path with task name
    combined = os.path.join(args.output, args.task)
    os.makedirs(combined, exist_ok=True)
    
    # print model name and path
    print(f"Model name: {args.model_name}")
    print(f"Model path: {args.model_path}")
    print("Model loaded and sharded...")

    if args.task == "loopholes":
        setup_loophole_task(args, model)
    elif args.task == "politeness":
        setup_politeness_task(args, model)

if __name__ == "__main__":
    main()