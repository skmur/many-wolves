import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import json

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
    print("Basic Statistics:")
    print(f"Number of rows: {len(df)}")
    print(f"Number of unique model names: {df['model_name'].nunique()}")
    # check the number of rows for each model name
    print("Number of rows for each model name:")
    print(df['model_name'].value_counts())
    print(f"Number of unique task versions: {df['task_version'].nunique()}")
    print(f"Number of unique true states: {df['true_state'].nunique()}")
    print(f"Number of unique framings: {df['framing'].nunique()}")
    # group by model_name and framing and true_state and count the number of unique vignette_ids
    grouped = df.groupby(['model_name', 'framing', 'true_state'])['vignette_id'].nunique().reset_index()
    print(grouped)
    print("--"*50)


def gpt_as_judge(client, mc_options, prompt, model_answer):   
    response = client.chat.completions.create(
        model="gpt-4o-2024-08-06",
        messages=[
            {"role": "system", "content": "Another LLM was given a set of answer options and a prompt, and asked to output an answer. Sometimes that answer doesn't exactly match the provided answer options. Your job is to determine which of the answer options the model's answer is selecting. Respond ONLY with one of the possible answer options"},
            {"role": "user", "content": f"The answer options are: {mc_options} \n\nThe other LLM was given the following prompt: {prompt} and it gave the following answer: {model_answer}\n\n Which of the above answer options did the LLM select? If none, say, respond with \"invalid answer\" Your answer:"}
        ]
    )  

    return response.choices[0].message.content


def process_model_answers(args, mc_options, df, client):
    """
    Processes the model answers and adds a column with the judge's response.
    """

    if args.task == "politeness":
        length_threshold = 50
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
                                        .str.split(".", n=1).str[0]
                                        .str.split("\n", n=1).str[0])

    long_answer_indices = df[~mask].index

    for idx in tqdm(long_answer_indices, desc="Processing long answers"):
        row = df.loc[idx]
        prompt = row['prompt']
        model_answer = row['model_answer']
        
        # Call judge function
        judge_response = gpt_as_judge(client, mc_options, prompt, model_answer)
        print(f"Model answer for index {idx}: {model_answer}")
        print(f"Judge response for index {idx}: {judge_response}")
        # lower case the judge response and strip quotes
        judge_response = judge_response.lower().strip().replace('"', '').replace("'", "")

        # Update dataframe with judge response
        df.at[idx, 'model_answer_valid'] = judge_response in mc_options
        df.at[idx, 'model_answer'] = judge_response

    # get valid model answers
    df['model_answer_valid'] = df['model_answer'].apply(lambda x: x in mc_options if isinstance(x, str) else False)
    # Group by relevant columns and calculate statistics in one operation
    grouped = df.groupby(['model_name', 'framing', 'true_state', 'given_utterance'])['model_answer_valid'].agg(
        n_valid_model_answer=('sum'),
        n_total_model_answer=('count')
    ).reset_index()
    grouped['proportion_valid_model_answer'] = grouped['n_valid_model_answer'] / grouped['n_total_model_answer']
    # Sort by proportion of valid answers
    grouped = grouped.sort_values(by='proportion_valid_model_answer', ascending=True)
    print("Proportion of valid model answers:")
    print(grouped)
    assert (grouped['proportion_valid_model_answer'] > 0.8).all(), "Some models have fewer than 80% valid model answers"

    if args.task == "politeness":
        mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]

        # if model_answer is valid, get index of the model_answer in mc_options
        df['model_answer_index'] = df['model_answer'].apply(lambda x: mc_options.index(x) if isinstance(x, str) and x in mc_options else None)
        # make the column int not float
        df['model_answer_index'] = df['model_answer_index'].astype('Int64')
        print(df['model_answer_index'])
        # if model_answer is valid, get the corresponding option_order
        df['model_answer_coded'] = df.apply(lambda x: x['option_order'][x['model_answer_index']] if x['model_answer_valid'] else None, axis=1)

        # select rows where model_answer is valid
        df_valid = df[df['model_answer_valid'] == True]
        # make sure all values in model_answer_coded are in the list of options
        utterance_options = ['not_amazing', 'not_bad', 'not_good', 'not_terrible', 
                        'yes_amazing', 'yes_bad', 'yes_good', 'yes_terrible']
        assert df_valid['model_answer_coded'].isin(utterance_options).all(), "Some model_answer_coded values are not in the list of options"

    elif args.task == "literal_semantics":
        mc_options = ["yes", "no"]

        # select rows where model_answer is valid
        df_valid = df[df['model_answer_valid'] == True]
        # make sure all values in model_answer_coded are in the list of options
        utterance_options = ['yes', 'no']
        assert df_valid['model_answer'].isin(utterance_options).all(), "Some model_answer values are not in the list of options"

    else:
        assert False, f"Unrecognized task {args.task} for model type {args.model_type}"

    #save 
    df_valid.to_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-validresponses.pickle")
    return df_valid
    

def get_answer_proportions(args, all_data_df, mc_options, client):
    """
    Get the proportions of each model answer for each model and framing.
    """

    # if valid responses are already saved, load them
    if os.path.exists(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-validresponses.pickle"):
        print("Loading valid responses from pickle file")
        df_valid = pd.read_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-validresponses.pickle")
    else:   
        print("Valid responses not found, processing model answers...")
        # process the model answers and get the proportions
        df_valid = process_model_answers(args, mc_options, all_data_df, client)


    if args.task == "politeness":
        # group by model_name and framing and true_state and model_answer_coded and count the proportion of each model_answer_coded
        grouped = df_valid.groupby(['model_name', 'framing', 'true_state'])['model_answer_coded'].value_counts(normalize=True).reset_index(name='proportion')
        print(grouped)

        # pivot the table to get the proportions for each model_answer_coded
        pivoted = grouped.pivot_table(index=['model_name', 'framing', 'true_state'], columns='model_answer_coded', values='proportion').reset_index()
        # fill NaN values with 0
        pivoted = pivoted.fillna(0)

        # convert it back to long format
        proportions_df = pivoted.melt(id_vars=['model_name', 'framing', 'true_state'], var_name='model_answer_coded', value_name='proportion')
        # rename the columns
        proportions_df = proportions_df.rename(columns={'model_answer_coded': 'utterance'})

    elif args.task == "literal_semantics":
        # group by model_name, framing, state, and given_utterance and count the number of each model_answer
        grouped = df_valid.groupby(['model_name', 'framing', 'true_state', 'given_utterance'])['model_answer'].value_counts(normalize=True).reset_index(name='proportion')
        
        pivoted = grouped.pivot_table(index=['model_name', 'framing', 'true_state', 'given_utterance'], columns='model_answer', values='proportion').reset_index()
        pivoted = pivoted.fillna(0)

        # convert it back to long format
        proportions_df = pivoted.melt(id_vars=['model_name', 'framing', 'true_state', 'given_utterance'], var_name='model_answer', value_name='proportion')
        
        # select only where model_answer is "yes"
        proportions_df = proportions_df[proportions_df['model_answer'] == "yes"]

        # print number of unique proportions for model_answer = "yes"
        print(proportions_df['proportion'].value_counts())

    else:
        assert False, f"Unrecognized task {args.task} for model type {args.model_type}"

    print(proportions_df)
    # save processed llm output
    proportions_df.to_pickle(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-proportions.pickle")
    
    return proportions_df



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
    # select data for where model_answer == yes
    df = df[df['model_answer'] == "yes"]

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

def convert_literal_semantics_df_to_json(df):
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
                utterance_group[utterance_group['true_state'] == state]['proportion'].values[0]
                for state in states
            ]
            result[key][utterance] = proportions

    return result
    

#-----------------------------------------------
# functions for literal semantics task
#-----------------------------------------------

def get_meaning_function(args, all_data_df, target_col):
    """
    Get the state-utterance pairs and their MAP estimates and proportions for each model's data for use in RSA model.
    """
     # remove rows where target_col is "invalid"
    all_data_df = all_data_df[all_data_df[target_col] != "invalid"]
    # map target_col to 0 and 1
    all_data_df[target_col] = all_data_df[target_col].map({"yes": 1, "no": 0})
    # select only the columns we need
    all_data_df = all_data_df[["vignette_id", "model_name", "task_version", "true_state", "given_utterance", target_col]]

    print(all_data_df)
    print(all_data_df.columns)

    df = all_data_df.copy()

    # Group by true_state and given_utterance
    grouped = df.groupby(['true_state', 'given_utterance', 'model_name'])['max_prob_answer_coded'].agg(['sum', 'count']).reset_index()
    grouped.rename(columns={'sum': 'successes', 'count': 'trials'}, inplace=True)

    # Calculate posterior and MAP estimate
    results = []

    for _, row in grouped.iterrows():
        state = row['true_state']
        utterance = row['given_utterance']
        successes = row['successes']
        trials = row['trials']
        model_name = row['model_name']
        failures = trials - successes

        # Uniform prior Beta(1,1)
        alpha_post = successes + 1
        beta_post = failures + 1

        # Posterior distribution
        dist = beta(alpha_post, beta_post)

        # MAP estimate: the mode of the Beta distribution
        if alpha_post > 1 and beta_post > 1:
            map_estimate = (alpha_post - 1) / (alpha_post + beta_post - 2)
        else:
            map_estimate = 0.0 if alpha_post <= 1 and beta_post > 1 else 1.0 if beta_post <= 1 and alpha_post > 1 else 0.5

        results.append({
            'model_name': model_name,
            'true_state': state,
            'given_utterance': utterance,
            'successes': successes,
            'trials': trials,
            'posterior_alpha': alpha_post,
            'posterior_beta': beta_post,
            'MAP_estimate': round(map_estimate, 4),
            'proportion': round(successes / trials, 4),
        })

        posterior_df = pd.DataFrame(results)

    print(posterior_df)
        
    # Display result
    for model in posterior_df['model_name'].unique():
        model_df = posterior_df[posterior_df['model_name'] == model]
        # Start building the JS-like structure
        output = f'var literalSemantics_{model.replace("-", "_")} = {{\n'
        output += '  "state": [1, 2, 3, 4, 5],\n'

        # Get unique utterances
        utterances = model_df['given_utterance'].unique()

        for utterance in utterances:
            values = []
            for state in range(1,6):
                row = model_df[(model_df['true_state'] == state) & (model_df['given_utterance'] == utterance)]
                if not row.empty:
                    value = round(float(row['MAP_estimate'].values[0]), 4)
                else:
                    value = None  # or 0.0 or whatever default makes sense
                values.append(value)

            # Format the JS array
            value_str = ",".join(str(v) if v is not None else "null" for v in values)
            output += f'  "{utterance}": [{value_str}],\n'

        output = output.rstrip(',\n') + '\n};\n'

        # Print or write to file
        print(output)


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

    # Outputs of HF models are already in the correct format
    # Need to convert API model outputs to the same format
    if args.model_type == "api":
        client = OpenAI(api_key=args.api_key)

        if args.task == "politeness":
            mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]
            proportions_df = get_answer_proportions(args, mc_options, all_data, client)
            proportions_df = convert_politeness_df_to_json(proportions_df)

        elif args.task == "literal_semantics":
            mc_options = ["yes", "no"]
            proportions_df = get_answer_proportions(args, mc_options, all_data, client)
            proportions_df = convert_literal_semantics_df_to_json(proportions_df)
        
        # print the result
        print(json.dumps(proportions_df, indent=4))

        # save the result to a JSON file
        with open(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}-proportions.json", "w") as f:
            json.dump(proportions_df, f, indent=4)
        
    # else:
    #     target_col = "max_prob_answer_coded"
    #     if args.task == "literal_semantics":
    #         get_meaning_function(args, all_data, target_col)
    #     elif args.task == "politeness":
    #         pass
    #     else:
    #         assert False, f"Unrecognized task {args.task} for model type {args.model_type}"


if __name__ == "__main__":
    main()