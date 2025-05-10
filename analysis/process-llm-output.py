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
    directory = f"../llm-output/{args.task}/{args.model_type}/"

    all_dataframes = []
    for filename in os.listdir(directory):
        if "all" not in filename and filename.endswith(".pickle"):
            print(filename)
            file_path = os.path.join(directory, filename)
            print(f"Loading {file_path}")
            with open(file_path, "rb") as f:
                df = pickle.load(f)
                all_dataframes.append(df)

    print("--"*50)

    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        combined_df.to_pickle(f"{directory}/all-{args.task}-{args.vignette_scale}.pickle")
        return combined_df
    else:
        assert False, "No dataframes found in the specified directory."

def print_basic_stats(df):
    """
    Prints basic statistics of the dataframe.
    """
    print(df.columns)
    print(df['model_answer'])
    # print("Basic Statistics:")
    # print(f"Number of rows: {len(df)}")
    # print(f"Number of unique model names: {df['model_name'].nunique()}")
    # # check the number of rows for each model name
    # print("Number of rows for each model name:")
    # print(df['model_name'].value_counts())
    # print(f"Number of unique task versions: {df['task_version'].nunique()}")
    # print(f"Number of unique true states: {df['true_state'].nunique()}")
    # print(f"Number of unique framings: {df['framing'].nunique()}")
    # # group by model_name and framing and true_state and count the number of unique vignette_ids
    # grouped = df.groupby(['model_name', 'framing', 'true_state'])['vignette_id'].nunique().reset_index()
    # print(grouped)
    # print("--"*50)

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
    # split model_answer on \n and take the first part
    df['model_answer'] = df['model_answer'].str.split("\n").str[0]
    df['model_answer'] = df['model_answer'].str.split(")").str[0]

    if args.task == "politeness":
        length_threshold = 25
    elif args.task == "literal_semantics":
        length_threshold = 10

    length_mask = df['model_answer'].str.len() < length_threshold
    explanation_mask = df['model_answer'].str.contains('Explanation|Reasoning', case=False, na=False)
    mask = length_mask | explanation_mask
    short_answers = df.loc[mask, 'model_answer']
    
    # Apply all transformations to short answers
    if not short_answers.empty:
        df.loc[mask, 'model_answer'] = (short_answers
                                        .str.lower()
                                        .str.split(".", n=1).str[0])

    long_answer_indices = df[~mask].index

    for idx in tqdm(long_answer_indices, desc="Processing long answers"):
        row = df.loc[idx]
        prompt = row['prompt']
        model_answer = row['model_answer']
        print(row['model_name'])
        
        # Call judge function
        judge_response = gpt_as_judge(client, mc_options, prompt, model_answer)

        if judge_response == "INVALID ANSWER":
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
    assert (grouped_validity['proportion_valid_model_answer'] > 0.8).all(), "Some models have fewer than 80% valid model answers"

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
    df_valid.to_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-validresponses.pickle")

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
    posterior_df.to_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-proportions.pickle")

    # ---------------------------------
    # STEP 3: convert the dataframe to a JSON-like structure
    # ---------------------------------
    print("Converting dataframe to JSON-like structure for RSA model...")
    json_posterior = convert_literal_semantics_df_to_json(posterior_df, target_col="posterior_mean")
    # print the result
    print(json.dumps(json_posterior, indent=4))

    # save the result to a JSON file
    with open(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-forRSA.json", "w") as f:
        json.dump(json_posterior, f, indent=4)

def convert_politeness_df_to_json(df):
    """
    Convert a DataFrame with columns [model_name, framing, true_state, utterance, proportion]
    to a nested JSON structure of the format:
    {
        "model_name_framing": {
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

    # Group by model_name and framing combination first
    for model_name in df['model_name'].unique():
        model_data = df[df['model_name'] == model_name]
        
        for framing in model_data['framing'].unique():
            # Create combined key for model_name and framing
            model_framing_key = f"{model_name}_{framing}"
            result[model_framing_key] = {}
            
            framing_data = model_data[model_data['framing'] == framing]
            
            for true_state in framing_data['true_state'].unique():
                # Use true_state directly as the key
                # Convert to int if needed, otherwise keep as is
                true_state_key = int(true_state) if str(true_state).isdigit() else true_state
                
                # Initialize the inner dictionary for this true_state
                result[model_framing_key][true_state_key] = {}
                
                # Get all utterances and their proportions for this combination
                filtered_data = framing_data[framing_data['true_state'] == true_state]
                
                for _, row in filtered_data.iterrows():
                    utterance = row['utterance']
                    proportion = row['proportion']
                    result[model_framing_key][true_state_key][utterance] = proportion

    return result

def process_politeness(args, df, client):
    """
    Processes the model answers and adds a column with the judge's response.
    """
    mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]
    utterance_options = ['not_amazing', 'not_bad', 'not_good', 'not_terrible', 
                       'yes_amazing', 'yes_bad', 'yes_good', 'yes_terrible']
    scenarios_df = pd.read_csv("../task-data/politeness-vignettes-all-framings-5stars.csv")
    scenarios_df = scenarios_df[["vignette_id", "framing", "true_state", "BB"]]
    print(scenarios_df.columns)
    print(scenarios_df.head())

    # 2 options in this setting: 
    # for closed "api" models, the model answers are completely unprocessed, so we need to calculate the proportions from counts of model_answer_coded
    if args.model_type == "api":
        # if valid responses are already saved, load them
        if os.path.exists(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-validresponses.pickle"):
            print("Loading valid responses from pickle file...")
            df_valid = pd.read_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-validresponses.pickle")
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
            df_valid.to_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-validresponses.pickle")

        #------------------------------
        # STEP 2: merge with scenarios_df to get the BB column
        #------------------------------
        print("Merging with scenarios_df to get the BB column...")
        df_valid = df_valid.merge(scenarios_df, on=["vignette_id", "framing", "true_state"], how="left")
        print(df_valid.columns)

        #-----------------------------
        # STEP 3: get proportions of each model_answer_coded
        # for each combination of {model_name, framing, true_state}
        #-----------------------------
        cols_to_groupby = ['model_name', 'framing', 'true_state']
        # group by model_name and framing and true_state and model_answer_coded and count the proportion of each model_answer_coded
        grouped_proportions = df_valid.groupby(cols_to_groupby)['model_answer_coded'].value_counts(normalize=True).reset_index(name='proportion')

        # pivot the table to get the proportions for each model_answer_coded
        pivoted_proportions = grouped_proportions.pivot_table(index=cols_to_groupby, columns='model_answer_coded', values='proportion').reset_index()
        # fill NaN values with 0
        pivoted_proportions = pivoted_proportions.fillna(0)

        # convert it back to long format
        df_proportions = pivoted_proportions.melt(id_vars=cols_to_groupby, var_name='model_answer_coded', value_name='proportion')
        print(df_proportions)
        # rename the columns
        df_proportions = df_proportions.rename(columns={'model_answer_coded': 'utterance'})
        df_proportions.to_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-proportions.pickle")

    # for open "hf" models we groupby relevant columns and get average of normalized_probabilities 
    elif args.model_type == "hf":
        print("Merging with scenarios_df to get the BB column...")
        df = df.merge(scenarios_df, on=["vignette_id", "framing", "true_state"], how="left")
        print(df.columns)

        # group by model_name and framing and true_state and given_utterance and get the average of normalized_probabilities
        grouped_proportions = df.groupby(['model_name', 'framing', 'true_state', 'BB'])['reordered_probs'].apply(lambda x: np.mean(np.array(x.tolist()), axis=0)).reset_index()

    #-----------------------------
    # STEP 4: convert the dataframe to a JSON-like structure
    #-----------------------------
    print("Converting dataframe to JSON-like structure for RSA model...")
    json_proportions = convert_politeness_df_to_json(df_proportions)
    # print the result
    print(json.dumps(json_proportions, indent=4))
    # save the result to a JSON file
    with open(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-forRSA.json", "w") as f:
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
                        help="API key for OpenAI (to use as judge)")

    args = parser.parse_args()
    return args
    
def main():
    args = parse_args()

    # combine all dataframes for this model_type and task
    all_data = load_and_print_dataframes(args)
    print(f"Combined data for {args.model_type} and {args.task} has {len(all_data)} rows")
    print(all_data.head())

    print_basic_stats(all_data)
    client = OpenAI(api_key=args.api_key)

    if args.task == "literal_semantics":
        process_literal_semantics(args, all_data, client)
    elif args.task == "politeness":
        process_politeness(args, all_data, client)
    else:
        assert False, f"Unrecognized task {args.task} for model type {args.model_type}"

    # # Outputs of HF models are already in the correct format
    # # Need to convert API model outputs to the same format
    # if args.model_type == "api":
    #     client = OpenAI(api_key=args.api_key)

    #     if args.task == "politeness":
    #         mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]
    #         proportions_df = get_answer_proportions(args, mc_options, all_data, client)
    #         proportions_df = convert_politeness_df_to_json(proportions_df)

    #     elif args.task == "literal_semantics":
    #         mc_options = ["yes", "no"]
    #         proportions_df = get_answer_proportions(args, mc_options, all_data, client)
    #         proportions_df = convert_literal_semantics_df_to_json(proportions_df)
        
    # elif args.model_type == "hf":
    #     if args.task == "politeness":
    #         mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]
    #         proportions_df = get_answer_proportions(args, mc_options, all_data, client)
    #     elif args.task == "literal_semantics":
    #         pass
    #     else:
    #         assert False, f"Unrecognized task {args.task} for model type {args.model_type}"


if __name__ == "__main__":
    main()