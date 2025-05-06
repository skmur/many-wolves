import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
import argparse
import json


from scipy.stats import beta
from openai import OpenAI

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


def gpt_as_judge(client, prompt, model_answer):   
    response = client.chat.completions.create(
        model="gpt-3.5-turbo-0125",
        messages=[
            {"role": "system", "content": f"Given a prompt and another model's answer, please determine which option (a, b, or c) the model's answer is selecting. Respond ONLY with one of the letters corresponding to your answer. \n\nPrompt: {prompt}\n Model's answer: {model_answer}\n Response:"}
        ]
    )  

    return response.choices[0].message.content


def process_model_answers(args, df, client):
    """
    Processes the model answers and adds a column with the judge's response.
    """

    if args.task == "politeness":
        mc_options = ["a", "b", "c", "d", "e", "f", "g", "h"]
    elif args.task == "literal_semantics":
        mc_options = ["yes", "no"]
    else:
        assert False, f"Unrecognized task {args.task} for model type {args.model_type}"

    #---------------------
    # strip model answer to get just the mc option
    df['model_answer'] = df['model_answer'].str.lower()
    df['model_answer'] = df['model_answer'].apply(lambda x: x.split(")")[0] if isinstance(x, str) else x)     # split model_answer on ")" and get the first part
    df['model_answer'] = df['model_answer'].apply(lambda x: x.split("\n")[0] if isinstance(x, str) else x) # split model_answer on "\n" and get the first part

    #---------------------
    # check if the model_answer is in the list of options and add new column for model_answer_valid
    df['model_answer_valid'] = df['model_answer'].apply(lambda x: x in mc_options if isinstance(x, str) else False)
    # Group by relevant columns and calculate statistics in one operation
    grouped = df.groupby(['model_name', 'framing', 'true_state'])['model_answer_valid'].agg(
        n_valid_model_answer=('sum'),
        n_total_model_answer=('count')
    ).reset_index()
    grouped['proportion_valid_model_answer'] = grouped['n_valid_model_answer'] / grouped['n_total_model_answer']
    # Sort by proportion of valid answers
    grouped = grouped.sort_values(by='proportion_valid_model_answer', ascending=True)
    # make sure all proportions are greater than 0.8
    assert (grouped['proportion_valid_model_answer'] > 0.8).all(), "Some models have fewer than 80% valid model answers"
    print(grouped)
    #---------------------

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
    

    # group by model_name and framing and true_state and model_answer_coded and count the proportion of each model_answer_coded
    grouped = df_valid.groupby(['model_name', 'framing', 'true_state'])['model_answer_coded'].value_counts(normalize=True).reset_index(name='proportion')
    print(grouped)
    # pivot the table to get the proportions for each model_answer_coded
    pivoted = grouped.pivot_table(index=['model_name', 'framing', 'true_state'], columns='model_answer_coded', values='proportion').reset_index()
    # fill NaN values with 0
    pivoted = pivoted.fillna(0)

    print(pivoted)

    # convert it back to long format
    df_long = pivoted.melt(id_vars=['model_name', 'framing', 'true_state'], var_name='model_answer_coded', value_name='proportion')
    # rename the columns
    df_long = df_long.rename(columns={'model_answer_coded': 'utterance'})

    print(df_long)

    return df_long


    # df['judge_response'] = None
    # for index, row in tqdm.tqdm(df.iterrows(), total=len(df)):
    #     prompt = row['prompt']
    #     model_answer = row['model_answer']
    #     judge_response = gpt_as_judge(client, prompt, model_answer)
    #     df.at[index, 'judge_response'] = judge_response

    # return df

def convert_df_to_json(args, df):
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

    # print the result
    print(json.dumps(result, indent=4))

    # save the result to a JSON file
    with open(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.vignette_scale}.json", "w") as f:
        json.dump(result, f, indent=4)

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
    # WORKS FOR POLITENESS TASK --> NEED TO GET WORKING FOR LITERAL SEMANTICS TASK
    if args.model_type == "api":
        target_col = "model_answer"
        client = OpenAI(api_key=args.api_key)
        df_long = process_model_answers(args, all_data, client)
        # convert the dataframe to a nested JSON structure
        json_data = convert_df_to_json(args, df_long)


        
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