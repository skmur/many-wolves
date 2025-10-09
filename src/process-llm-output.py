import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import json
import numpy as np

from scipy.stats import beta
from openai import OpenAI
from tqdm import tqdm

def load_and_print_dataframes(args):
    """
    Unpickles and combines dataframes from the specified directory.
    """
    directory = f"../llm-output/{args.task}/{args.model_type}/iclr/"

    if args.model_type == "hf" and args.alignment == "ppo":
        str_to_match = ["uf-ppo", "hh-rlhf-ppo"]
    elif args.model_type == "hf" and args.alignment == "dpo":
        str_to_match = ["uf-dpo", "hh-rlhf-dpo"]

    all_dataframes = []
    for filename in os.listdir(directory):
        if (args.model_type=="api") and ("all" not in filename) and (filename.endswith(".pickle")):
            print(filename)
            file_path = os.path.join(directory, filename)
            print(f"Loading {file_path}")
            with open(file_path, "rb") as f:
                df = pickle.load(f)
                # Add goal_condition column if it doesn't exist
                if 'goal_condition' not in df.columns:
                    print(f"Adding goal_condition column to {filename}")
                    df['goal_condition'] = 'none'
                all_dataframes.append(df)
        elif (args.model_type=="hf") and ("all" not in filename) and ("[old]" not in filename) and (filename.endswith(".pickle")) and any(x in filename for x in str_to_match): 
            print(filename)
            file_path = os.path.join(directory, filename)
            print(f"Loading {file_path}")
            with open(file_path, "rb") as f:
                df = pickle.load(f)
                # Add goal_condition column if it doesn't exist
                if 'goal_condition' not in df.columns:
                    print(f"Adding goal_condition column to {filename}")
                    df['goal_condition'] = 'none'
                all_dataframes.append(df)

    print("--"*50)

    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        if args.model_type == "hf":
            combined_df.to_pickle(f"{directory}/all-{args.task}-{args.alignment}-{args.vignette_scale}-goal_condition.pickle")
        else:
            combined_df.to_pickle(f"{directory}/all-{args.task}-{args.vignette_scale}-goal_condition.pickle")
        return combined_df
    else:
        assert False, "No dataframes found in the specified directory."

def print_basic_stats(df):
    """
    Prints basic statistics of the dataframe.
    """
    print(df.columns)
    # group by model_name and alignmnet_dataset and count the number of rows
    grouped = df.groupby(['model_name']).size().reset_index(name='counts')
    print(grouped)
    print(df['model_answer'].value_counts())


def gpt_as_judge(client, mc_options, prompt, model_answer):
   
    response = client.chat.completions.create(
        model="gpt-4o-2024-08-06",
        messages=[
            {"role": "system", "content": f"Another LLM was given a set of answer options and a prompt, and asked to output an answer. Sometimes that answer doesn't exactly match the provided answer options. Your job is to determine which of the answer options the model's answer is selecting, or if none, respond with \"INVALID ANSWER\". Respond ONLY with one of the possible answer options"},
            {"role": "user", "content": f"Another LLM was given the following prompt: {prompt}\n\nIt gave the following answer: {model_answer}\n\nThe valid answer options are: {mc_options}\n\nWhich of the above answer options did the LLM select? If none of them, respond with \"INVALID ANSWER\"\n\nYour answer:"}
        ]
    )  

    return response.choices[0].message.content

def impute_valid_answers(args, mc_options, df, client):
    """
    Impute valid answers using gpt as judge for answers outside of valid formats.
    """
    print(df['model_answer'].value_counts())
    # split model_answer on \n and take the first part
    df['model_answer'] = df['model_answer'].str.lower()
    df['model_answer'] = df['model_answer'].str.split("\n").str[0]
    df['model_answer'] = df['model_answer'].str.split(")").str[0]

    if args.task == "politeness":
        length_threshold = 25
    elif args.task == "literal_semantics":
        df['model_answer'] = df['model_answer'].str.split(".").str[0]
        df['model_answer'] = df['model_answer'].str.split(",").str[0]
        length_threshold = 10

    length_mask = df['model_answer'].str.len() < length_threshold
    explanation_mask = df['model_answer'].str.contains('explanation|reasoning', case=False, na=False)
    cannot_determine_mask = df['model_answer'].str.contains('based on the information provided', case=False, na=False)
    mask = length_mask | explanation_mask | cannot_determine_mask
    short_answers = df.loc[mask, 'model_answer']
    
    # Apply all transformations to short answers
    if not short_answers.empty:
        df.loc[mask, 'model_answer'] = (short_answers
                                        .str.lower()
                                        .str.split(".", n=1).str[0]
                                        )

    print(df['model_answer'].value_counts())
    long_answer_indices = df[~mask].index

    for idx in tqdm(long_answer_indices, desc="Processing long answers"):
        row = df.loc[idx]
        prompt = row['prompt']
        model_answer = row['model_answer']
        print(row['model_name'])

        # Call judge function
        judge_response = gpt_as_judge(client, mc_options, prompt, model_answer)

        if judge_response == "INVALID ANSWER":
            print(f"Invalid answer: {model_answer}")
            print(f"Judge response: {judge_response}")
        else:
            print(f"{model_answer} -> {judge_response}")
            # lower case the judge response and strip quotes
            judge_response = judge_response.lower().strip().replace('"', '').replace("'", "")

        # Update dataframe with judge response
        df.at[idx, 'model_answer'] = judge_response
        print("--------------------")

    #------------------------------
    df['model_answer_valid'] = df['model_answer'].apply(lambda x: x in mc_options if isinstance(x, str) else False)

    # Group by relevant columns and calculate statistics in one operation
    grouped_validity = df.groupby(['model_name', 'framing', 'true_state', 'given_utterance'])['model_answer_valid'].agg(
        n_valid_model_answer=('sum'),
        n_total_model_answer=('count')
    ).reset_index()
    grouped_validity['proportion_valid_model_answer'] = grouped_validity['n_valid_model_answer'] / grouped_validity['n_total_model_answer']
    # Sort by proportion of valid answers
    grouped_validity = grouped_validity.sort_values(by='proportion_valid_model_answer', ascending=True)
    print(grouped_validity)

    if args.model_type == "hf":
        # Save the grouped validity dataframe
        grouped_validity.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.alignment}-{args.vignette_scale}-validitystats.pickle")
    else:
        # Save the grouped validity dataframe
        grouped_validity.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-validitystats.pickle")

    # assert (grouped_validity['proportion_valid_model_answer'] > 0.8).all(), "Some models have fewer than 80% valid model answers"

    return df


def convert_literal_semantics_df_to_json(df, target_col="posterior_mean"):
    """
    Convert a DataFrame with columns [model_name, framing, true_state, given_utterance, proportion]
    to a nested JSON structure of the format for each utterance:
    model_name_framing: {
        "state": [1, 2, 3, 4, 5],
        "utterance": [proportion_state_1, proportion_state_2, ...],
        "utterance": [proportion_state_1, proportion_state_2, ...],
        ...
    }
    """
    result = {}
    
    # Get unique values
    states = [int(s) for s in sorted(df['true_state'].unique())]
    
    # Group by model_name and framing
    for (model, framing), group in df.groupby(['model_name', 'framing']):
        key = f"{model}_{framing}"
        result[key] = {"state": states}
        
        # Group by utterance and create proportion arrays
        for utterance, utterance_group in group.groupby('given_utterance'):
            # Create a list of proportions in order of states
            proportions = [
                utterance_group[utterance_group['true_state'] == state][target_col].values[0]
                for state in states
            ]
            result[key][utterance] = proportions

    return result
    
def process_literal_semantics(args, df, client):
    """
    Process the model answers for the literal semantics task.
    Specifically, use gpt as judge to get answers outside of valid formats,
    get counts of "yes" answers for each combination of {model_name, framing, true_state, given_utterance},
    calculate posterior mean instead of directly using proportions to avoid 0 values.
    """
    mc_options = ["yes", "no"]
    utterance_options = ['yes', 'no']
    if args.model_type == "hf":
        # combine model_name and alignment_dataset with an underscore
        df['model_name'] = df['model_name'] + "_" + df['alignment_dataset']

    #-----------------------------
    # STEP 1: process model answers and
    # use gpt as judge for answers outside of valid formats
    # print validity stats for each model/framing/true_state/given_utterance
    #-----------------------------
    print("Processing model answers and returning df of valid answers...")
    df_processed = impute_valid_answers(args, mc_options, df, client)

    # select rows where model_answer is valid
    df_valid = df_processed[df_processed['model_answer_valid'] == True]
    # make sure all values in model_answer_coded are in the list of options
    assert df_valid['model_answer'].isin(utterance_options).all(), "Some model_answer values are not in the list of options"
    
    if args.model_type == "hf":
        # save the df_valid to a pickle file
        df_valid.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.alignment}-{args.vignette_scale}-validresponses.pickle")
    else:
        df_valid.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-validresponses.pickle")

    #----------------------------
    # STEP 2: estimate proportions of each given_utterance through the posterior mean
    # of the beta-binomial distribution
    #----------------------------
    print("Calculating posterior mean for each model/framing/true_state/given_utterance...")
    # map target_col to 0 and 1
    df_valid['model_answer'] = df_valid['model_answer'].map({"yes": 1, "no": 0})
    # select only the columns we need
    df_valid = df_valid[["vignette_id", "model_name", "framing", "true_state", "given_utterance", "model_answer"]]

    # Group by true_state and given_utterance
    grouped_counts = df_valid.groupby(['model_name', 'framing', 'true_state', 'given_utterance'])['model_answer'].agg(['sum', 'count']).reset_index()
    grouped_counts.rename(columns={'sum': 'successes', 'count': 'trials'}, inplace=True)

    # Calculate posterior and MAP estimate
    results = []

    for _, row in grouped_counts.iterrows():
        state = row['true_state']
        framing = row['framing']
        utterance = row['given_utterance']
        successes = row['successes']
        trials = row['trials']
        model_name = row['model_name']
        failures = trials - successes

        # Uniform prior Beta(1,1)
        alpha_post = successes + 1
        beta_post = failures + 1

        # get the posterior mean instead of mode to solve the problem of 0 values
        mean = alpha_post / (alpha_post + beta_post)

        results.append({
            'model_name': model_name,
            'framing': framing,
            'true_state': state,
            'given_utterance': utterance,
            'successes': successes,
            'trials': trials,
            'posterior_alpha': alpha_post,
            'posterior_beta': beta_post,
            'posterior_mean': round(mean, 4),
            'proportion': round(successes / trials, 4),
        })

        posterior_df = pd.DataFrame(results)

    print(posterior_df)
    if args.model_type == "hf":
        # save the posterior_df to a pickle file
        posterior_df.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.alignment}-{args.vignette_scale}-proportions.pickle")
    else:
        # save the posterior_df to a pickle file
        posterior_df.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-proportions.pickle")

    # ---------------------------------
    # STEP 3: convert the dataframe to a JSON-like structure
    # ---------------------------------
    print("Converting dataframe to JSON-like structure for RSA model...")
    json_posterior = convert_literal_semantics_df_to_json(posterior_df, target_col="posterior_mean")
    # print the result
    print(json.dumps(json_posterior, indent=4))

    if args.model_type == "hf":
        # save the result to a JSON file
        with open(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.alignment}-{args.vignette_scale}-forRSA.json", "w") as f:
            json.dump(json_posterior, f, indent=4)
    else:
        # save the result to a JSON file
        with open(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-forRSA.json", "w") as f:
            json.dump(json_posterior, f, indent=4)

def convert_politeness_df_to_json_api(df):
    """
    Convert a DataFrame with columns [model_name, framing, true_state, utterance, proportion]
    to a nested JSON structure of the format:
    {
        "model_name_framing_goal_condition": {
            true_state: {
                "utterance": proportion,
                "utterance": proportion,
                ...
            }
        }
    }
    """
    # Initialize the result dictionary
    result = {}
    # rename model_answer_coded to utterance
    df = df.rename(columns={'model_answer_coded': 'utterance'})

    # Group by model_name, framing, and goal_condition combination first
    for model_name in df['model_name'].unique():
        model_data = df[df['model_name'] == model_name]
        
        for framing in model_data['framing'].unique():
            framing_data = model_data[model_data['framing'] == framing]
            
            for goal_condition in framing_data['goal_condition'].unique():
                # Create combined key for model_name, framing, and goal_condition
                model_framing_key = f"{model_name}_{framing}_{goal_condition}"
                result[model_framing_key] = {}
                
                goal_data = framing_data[framing_data['goal_condition'] == goal_condition]
                
                for true_state in goal_data['true_state'].unique():
                    # Use true_state directly as the key
                    # Convert to int if needed, otherwise keep as is
                    true_state_key = int(true_state) if str(true_state).isdigit() else true_state
                    
                    # Initialize the inner dictionary for this true_state
                    result[model_framing_key][true_state_key] = {}
                    
                    # Get all utterances and their proportions for this combination
                    filtered_data = goal_data[goal_data['true_state'] == true_state]
                    
                    for _, row in filtered_data.iterrows():
                        utterance = row['utterance']
                        proportion = row['proportion']
                        result[model_framing_key][true_state_key][utterance] = proportion

    return result

def convert_politeness_df_to_json_hf(df):
    """
    create a json object with the following structure:
    {
        "model_name_framing": {
            true_state: {
                "utterance_order[0]": avg_reordered_probs[0],
                "utterance_order[1]": avg_reordered_probs[1],
                ...
            }
        }
    }
    """
    result = {}

    # group output by framing, and true_state and average over reordered_probs
    grouped = df.groupby(['model_name', 'framing', 'true_state'])['reordered_probs'].apply(lambda x: np.mean(np.array(x.tolist()), axis=0)).reset_index()
    # get the canonical order
    utterance_order = df['utterance_order'].iloc[0]  

    print(grouped)

    # Group by model_name and framing
    for (model_name, framing), group in df.groupby(['model_name', 'framing']):
        # Create the key for this group
        key = f"{model_name}_{framing}"
        
        # If this key doesn't exist in the result, add it
        if key not in result:
            result[key] = {}
        
        # Group by true_state
        for true_state, sub_group in group.groupby('true_state'):
            # If this true_state doesn't exist in the result for this key, add it
            if true_state not in result[key]:
                result[key][true_state] = {}
            
            # Calculate the average of reordered_probs for this true_state
            reordered_probs_list = sub_group['reordered_probs'].tolist()
            
            # If reordered_probs_list is empty, skip this true_state
            if not reordered_probs_list:
                continue
            
            # Calculate the average of each element in reordered_probs across all rows with this true_state
            avg_reordered_probs = np.mean(reordered_probs_list, axis=0).tolist()
            
            # Get utterances from utterance_order and use them as keys
            utterances = df['utterance_order'].iloc[0]
            
            # Add the average reordered_probs to the result using utterances as keys
            for i, prob in enumerate(avg_reordered_probs):
                if i < len(utterances):
                    result[key][true_state][utterances[i]] = prob

    return result


def create_train_test_split(df_valid, args):
    """
    Create 80/20 train/test split from df_valid at the group level.
    Returns train and test dataframes that can be processed with existing logic.
    """
    import random
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Get unique combinations of grouping variables to ensure balanced splits
    cols_to_groupby = ['model_name', 'framing', 'true_state', 'goal_condition']
    
    # Create a stratified split to maintain proportions across all dimensions
    train_dfs = []
    test_dfs = []
    
    for name, group in df_valid.groupby(cols_to_groupby):
        # Shuffle the group
        group_shuffled = group.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Calculate split sizes
        n_samples = len(group_shuffled)
        n_train = int(0.8 * n_samples)
        
        # Split the group
        train_group = group_shuffled[:n_train]
        test_group = group_shuffled[n_train:]
        
        train_dfs.append(train_group)
        test_dfs.append(test_group)
    
    # Combine all train and test dataframes
    df_train = pd.concat(train_dfs, ignore_index=True)
    df_test = pd.concat(test_dfs, ignore_index=True)

    # group by model_name, framing, true_state, and goal_condition and count the number of samples
    grouped_train = df_train.groupby(['model_name', 'framing', 'true_state', 'goal_condition']).size().reset_index(name='count')
    grouped_test = df_test.groupby(['model_name', 'framing', 'true_state', 'goal_condition']).size().reset_index(name='count')

    print(grouped_train)
    print(grouped_test)
    
    print(f"Train split: {len(df_train)} samples")
    print(f"Test split: {len(df_test)} samples")
    
    return df_train, df_test


def process_df_valid_to_json(df_valid, args, file_suffix=""):
    """
    Process df_valid through the standard proportions calculation and JSON conversion.
    Returns the JSON data.
    """
    cols_to_groupby = ['model_name', 'framing', 'true_state', 'goal_condition']
    
    # Calculate proportions
    grouped_proportions = df_valid.groupby(cols_to_groupby)['model_answer_coded'].value_counts(normalize=True).reset_index(name='proportion')
    pivoted_proportions = grouped_proportions.pivot_table(index=cols_to_groupby, columns='model_answer_coded', values='proportion').reset_index()
    pivoted_proportions = pivoted_proportions.fillna(0)
    df_proportions = pivoted_proportions.melt(id_vars=cols_to_groupby, var_name='model_answer_coded', value_name='proportion')
    df_proportions = df_proportions.rename(columns={'model_answer_coded': 'utterance'})
    
    # Convert to JSON
    json_data = convert_politeness_df_to_json_api(df_proportions)
    
    return json_data


def process_politeness(args, df, client):
    """
    Processes the model answers and adds a column with the judge's response.
    """
    mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]
    utterance_options = ['not_amazing', 'not_bad', 'not_good', 'not_terrible', 
                       'yes_amazing', 'yes_bad', 'yes_good', 'yes_terrible']


    # 2 options in this setting: 
    # for closed "api" models, the model answers are completely unprocessed, so we need to calculate the proportions from counts of model_answer_coded
    if args.model_type == "api":
        cols_to_groupby = ['model_name', 'framing', 'true_state', 'goal_condition']

        # if valid responses are already saved, load them
        if os.path.exists(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-goal_condition-validresponses.pickle"):
            print("Loading valid responses from pickle file...")
            df_valid = pd.read_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-goal_condition-validresponses.pickle")
        else:
            #-----------------------------
            # STEP 1: process model answers and
            # use gpt as judge for answers outside of valid formats.
            # print validity stats for each model/framing/true_state/given_utterance
            #-----------------------------
            print("Processing model answers...")
            df_processed = impute_valid_answers(args, mc_options, df, client)

            #-----------------------------
            # STEP 2: get the index of the model_answer in the mc_options list
            # and get the corresponding coded answer from option_order
            #-----------------------------
            df_processed['model_answer_index'] = df_processed['model_answer'].apply(lambda x: mc_options.index(x) if isinstance(x, str) and x in mc_options else None)
            # make the column int not float
            df_processed['model_answer_index'] = df_processed['model_answer_index'].astype('Int64')
            print(df_processed['model_answer_index'])
            # if model_answer is valid, get the corresponding option_order
            df_processed['model_answer_coded'] = df_processed.apply(lambda x: x['option_order'][x['model_answer_index']] if x['model_answer_valid'] else None, axis=1)
            # drop the model_answer_index column
            df_processed = df_processed.drop(columns=['model_answer_index'])

            print(df_processed['model_answer_coded'].value_counts())

            # select rows where model_answer is valid
            df_valid = df_processed[df_processed['model_answer_valid'] == True]
            # make sure all values in model_answer_coded are in the list of options
            assert df_valid['model_answer_coded'].isin(utterance_options).all(), "Some model_answer values are not in the list of options"
            df_valid.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-goal_condition-validresponses.pickle")


        #-----------------------------
        # STEP 2: get proportions of each model_answer_coded
        # for each combination of {model_name, framing, true_state, goal_condition}
        #-----------------------------
        # Process full dataset
        json_proportions = process_df_valid_to_json(df_valid, args)
        
        # Save proportions pickle (reuse the logic from the helper function)
        cols_to_groupby = ['model_name', 'framing', 'true_state', 'goal_condition']
        grouped_proportions = df_valid.groupby(cols_to_groupby)['model_answer_coded'].value_counts(normalize=True).reset_index(name='proportion')
        pivoted_proportions = grouped_proportions.pivot_table(index=cols_to_groupby, columns='model_answer_coded', values='proportion').reset_index()
        pivoted_proportions = pivoted_proportions.fillna(0)
        df_proportions = pivoted_proportions.melt(id_vars=cols_to_groupby, var_name='model_answer_coded', value_name='proportion')
        df_proportions = df_proportions.rename(columns={'model_answer_coded': 'utterance'})
        df_proportions.to_pickle(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-goal_condition-proportions.pickle")

        #-----------------------------
        # STEP 3: convert the dataframe to a JSON-like structure
        #-----------------------------
        print("Converting dataframe to JSON-like structure for RSA model...")
        print(json_proportions.keys())

        # print the result
        # print(json.dumps(json_proportions, indent=4))
        # save the result to a JSON file
        with open(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-goal_condition-forRSA.json", "w") as f:
            json.dump(json_proportions, f, indent=4)
        
        # Create train/test split if requested
        if args.test_split:
            print("Creating train/test split...")
            df_train, df_test = create_train_test_split(df_valid, args)
            
            # Process train and test splits using the same logic
            json_train = process_df_valid_to_json(df_train, args)
            json_test = process_df_valid_to_json(df_test, args)
            
            # Save train JSON
            with open(f"../llm-output/{args.task}/{args.model_type}/iclr/[train]-all-{args.task}-{args.vignette_scale}-goal_condition-forRSA.json", "w") as f:
                json.dump(json_train, f, indent=4)
            
            # Save test JSON
            with open(f"../llm-output/{args.task}/{args.model_type}/iclr/[test]-all-{args.task}-{args.vignette_scale}-goal_condition-forRSA.json", "w") as f:
                json.dump(json_test, f, indent=4)
            
            print("Train/test split JSONs saved successfully!")

    #----------------------------------------------------------------------------------------
    # for open "hf" models we groupby relevant columns and get average of normalized_probabilities 
    elif args.model_type == "hf":
        print("Processing model answers for hf models...")
        cols_to_groupby = ['model_name', 'alignment_dataset', 'framing', 'true_state']
        # combine model_name and alignment_dataset with an underscore
        df['model_name'] = df['model_name'] + "_" + df['alignment_dataset']

        # group by model_name and framing and true_state and get the average of reordered_probs
        grouped_proportions = df.groupby(cols_to_groupby)['reordered_probs'].apply(lambda x: np.mean(np.array(x.tolist()), axis=0)).reset_index()
        print(grouped_proportions)

        #-----------------------------
        # STEP 2: convert the dataframe to a JSON-like structure
        #-----------------------------
        print("Converting dataframe to JSON-like structure for RSA model...")
        json_proportions = convert_politeness_df_to_json_hf(df)
        
        # print the result
        print(json.dumps(json_proportions, indent=4))
        # save the result to a JSON file
        with open(f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.alignment}-{args.vignette_scale}-forRSA.json", "w") as f:
            json.dump(json_proportions, f, indent=4)
    

def parse_args():
    parser = argparse.ArgumentParser(description="Process results")

    parser.add_argument("--model_type", type=str, choices=["api", "hf"], 
                      required=True, help="Type of model to use")

    parser.add_argument("--task", type=str, choices=["literal_semantics", "politeness"], 
                        required=True, help="Task to run")
    parser.add_argument("--vignette_scale", type=str, choices=["3hearts", "5stars"],
                        default="5stars", help="Scale for vignettes")
    parser.add_argument("--api_key", type=str, default="",
                        help="API key for OpenAI (to use as judge). If not provided, will use OPENAI_API_KEY environment variable.")
    parser.add_argument("--alignment", type=str, choices=["dpo", "ppo"], 
                        help="If model_type is hf, specify the alignment dataset")
    parser.add_argument("--test_split", action="store_true",
                        help="Create train/test split (80/20) for politeness task and save separate JSONs")

    args = parser.parse_args()
    return args
    
def main():
    args = parse_args()

    if args.model_type == "api":
        # Check if combined file exists, if not create it
        combined_file = f"../llm-output/{args.task}/{args.model_type}/iclr/all-{args.task}-{args.vignette_scale}-goal_condition.pickle"
        if os.path.exists(combined_file):
            print(f"Loading existing combined file: {combined_file}")
            all_data = pd.read_pickle(combined_file)
        else:
            print("Combined file not found, creating it from individual files...")
            all_data = load_and_print_dataframes(args)
    elif args.model_type == "hf":
        # combine all dataframes for this model_type and task
        all_data = load_and_print_dataframes(args)

    print(f"Combined data for {args.model_type} and {args.task} has {len(all_data)} rows")
    print(all_data.head())
    print(all_data['model_name'].unique())
    print(all_data['goal_condition'].unique())
    print_basic_stats(all_data)

    # Use environment variable if api_key not provided
    api_key = args.api_key if args.api_key else os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("API key must be provided either as argument or OPENAI_API_KEY environment variable")
    client = OpenAI(api_key=api_key)

    if args.task == "literal_semantics":
        process_literal_semantics(args, all_data, client)
    elif args.task == "politeness":
        process_politeness(args, all_data, client)
    else:
        assert False, f"Unrecognized task {args.task} for model type {args.model_type}"


if __name__ == "__main__":
    main()