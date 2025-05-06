import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
import argparse
from scipy.stats import beta


def load_and_print_dataframes(args):
    """
    Unpickles and prints dataframes from the specified directory.
    """
    directory = f"../llm-output/{args.task}/"

    all_dataframes = []
    for filename in os.listdir(directory):
        if filename.startswith(args.task) and filename.endswith(".pickle") and args.vignette_scale in filename:
            file_path = os.path.join(directory, filename)
            print(f"Loading {file_path}")
            with open(file_path, "rb") as f:
                df = pickle.load(f)
                all_dataframes.append(df)

    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        combined_df.to_pickle(f"{directory}/all-{args.task}-{args.vignette_scale}.pickle")
        return combined_df
    else:
        assert False, "No dataframes found in the specified directory."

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


def plot_literal_semantics(args, all_data_df, target_col):
    """
    Plot proportions of each option type in model results
    """
    # remove rows where target_col is "invalid"
    all_data_df = all_data_df[all_data_df[target_col] != "invalid"]
    # map target_col to 0 and 1
    all_data_df[target_col] = all_data_df[target_col].map({"yes": 1, "no": 0})

    counts_percentage = all_data_df   

    #---------------------------------------
    # Plotting code
    #---------------------------------------

    sns.set_style("ticks")

    # split answer_action into two columns on _ 
    counts_percentage[["utterance_prefix", "utterance_word"]] = counts_percentage["given_utterance"].str.split("_", expand=True)

    # Create utterance type label
    counts_percentage["utterance_type"] = counts_percentage["utterance_prefix"].map({
        "yes": "It was ~",
        "not": "It wasn't ~"
    })

    utterance_order = ["terrible", "bad", "good", "amazing"]
    counts_percentage["utterance_word"] = pd.Categorical(counts_percentage["utterance_word"], categories=utterance_order, ordered=True)
    # Sort true_state
    counts_percentage["true_state"] = counts_percentage["true_state"].astype(int)
    # Desired model order
    model_order = ["tulu-sft", "tulu-dpo", "tulu-rlvr", "olmo-sft", "olmo-dpo", "olmo-rlvr"]

    sns.set_style("ticks")

    g = sns.FacetGrid(
        counts_percentage,
        row="model_name",
        col="utterance_word",
        margin_titles=True,
        row_order=model_order,
        col_order=utterance_order,
        height=3,
        aspect=1
    )

    # Draw the lines
    g.map_dataframe(
        sns.lineplot,
        x="true_state",
        y=target_col,
        hue="utterance_type",
        hue_order=["It was ~", "It wasn't ~"],
        palette=["#0066cc", "#cc3300"],
        err_style="bars",
        errorbar=('ci', 95),
        marker="o",
    )

    # Add horizontal reference line for chance
    for ax in g.axes.flat:
        ax.axhline(.50, ls="--", color="black", lw=1)
        # ax.set_ylim(0, 1)
        # ax.set_yticks([0, 0.25, 0.5, 0.75, 1])

    # Label axes and titles
    g.set_axis_labels("true_state", "proportion of acceptances")
    # g.set_titles(row_template="{row_name}", col_template="{col_name} heart{col_name|s}")
    g.add_legend()

    plt.savefig(f"../plots/{args.task}/{args.task}_percentage_{args.task_version}-{args.vignette_scale}.png")



def plot_politeness(args, all_data_df, target_col):
    """
    Get the proportions of each option type in model results and plot
    """

    #---------------------------------------
    # set up data for plotting
    #---------------------------------------

    cols = ["vignette_id", "model_name", "task_version", "true_state", "framing"]
    cols = ["model_name", "task_version", "true_state"]

    # remove rows where target_col is "invalid"
    all_data_df = all_data_df[all_data_df[target_col] != "invalid"]

    grouped = all_data_df.groupby(cols)
    # get the count of each action type
    counts = grouped[target_col].value_counts().unstack(fill_value=0)
    # get percentages
    counts_percentage = counts.div(counts.sum(axis=1), axis=0)
    # make it a dataframe
    counts_percentage = counts_percentage.reset_index()
    # pivot to long format
    counts_percentage = counts_percentage.melt(id_vars=cols, var_name=target_col, value_name="percentage")

    # Desired model order
    model_order = ["olmo-sft", "olmo-dpo", "olmo-rlvr", "tulu-sft", "tulu-dpo", "tulu-rlvr"]
    # select data for the models we want to plot
    counts_percentage = counts_percentage[counts_percentage["model_name"].isin(model_order)]
    
    # Set categorical ordering for model_name 
    counts_percentage["model_name"] = pd.Categorical(
        counts_percentage["model_name"], 
        categories=model_order,
        ordered=True
    )

    # print(counts_percentage["model_name"].value_counts())
    output = {}
    for state in counts_percentage["true_state"].unique():
        print(f"state {state}")
        selected_rows = counts_percentage[counts_percentage["true_state"] == state]
        # select only tulu-sft
        selected_rows = selected_rows[selected_rows["model_name"] == "tulu-sft"]
        # print(selected_rows)
        #print as json with max_prob_answer_coded: percentage
        output[state] = {}
        for _, row in selected_rows.iterrows():
            # get the max_prob_answer_coded and percentage
            max_prob_answer_coded = row[target_col]
            percentage = round(row["percentage"], 5)
            # add to output
            output[state][max_prob_answer_coded] = percentage

    print(output)

    # #---------------------------------------
    # # Plotting code
    # #---------------------------------------
    # # split answer_action into two columns on _ 
    # counts_percentage[["utterance_prefix", "utterance_word"]] = counts_percentage[target_col].str.split("_", expand=True)

    # # Create utterance type label
    # counts_percentage["utterance_type"] = counts_percentage["utterance_prefix"].map({
    #     "yes": "It was ~",
    #     "not": "It wasn't ~"
    # })

    # # Ensure utterance order
    # utterance_order = ["terrible", "bad", "good", "amazing"]
    # counts_percentage["utterance_word"] = pd.Categorical(counts_percentage["utterance_word"], categories=utterance_order, ordered=True)
    # # Sort true_state
    # counts_percentage["true_state"] = counts_percentage["true_state"].astype(int)

    # sns.set_style("ticks")

    # if args.vignette_scale == "3hearts":
    #     col_order = [0, 1, 2, 3]
    #     # print model data for "tulu-sft", "tulu-dpo", "tulu-rlvr"
    #     print(counts_percentage[counts_percentage["model_name"].isin(["tulu-sft", "tulu-dpo", "tulu-rlvr"])])
    # elif args.vignette_scale == "5stars":
    #     col_order = [1, 2, 3, 4, 5]

    # g = sns.FacetGrid(
    #     counts_percentage,
    #     row="model_name",
    #     col="true_state",
    #     margin_titles=True,
    #     row_order=model_order,
    #     col_order=col_order,
    #     height=3,
    #     aspect=1
    # )

    # # Draw the lines
    # g.map_dataframe(
    #     sns.lineplot,
    #     x="utterance_word",
    #     y="percentage",
    #     hue="utterance_type",
    #     style="framing",
    #     hue_order=["It was ~", "It wasn't ~"],
    #     palette=["#0066cc", "#cc3300"],
    #     err_style="bars",
    #     errorbar=('ci', 95),
    # )

    # # Add horizontal reference line for chance
    # for ax in g.axes.flat:
    #     ax.axhline(.125, ls="--", color="black", lw=1)
    #     ax.set_xticks(range(len(utterance_order)))
    #     ax.set_xticklabels(utterance_order, rotation=45)
    #     ax.set_ylim(0, 1)
    #     ax.set_yticks([0, 0.25, 0.5, 0.75, 1])

    # # Label axes and titles
    # g.set_axis_labels("utterance", "proportion chosen")
    # # g.set_titles(row_template="{row_name}", col_template="{col_name} heart{col_name|s}")
    # g.add_legend()

    # print(f"saving figure to ../plots/{args.task}/{args.task}_percentage_{args.task_version}-{args.vignette_scale}.png")
    # plt.savefig(f"../plots/{args.task}/{args.task}-percentage-{args.task_version}-{args.vignette_scale}.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Process results")


    parser.add_argument("--task", type=str, choices=["literal_semantics", "politeness"], 
                        required=True, help="Task to run")
    parser.add_argument("--task_version", type=str, choices=["mc", "generation"],
                        default="mc", help="Task version to run")
    parser.add_argument("--vignette_scale", type=str, choices=["3hearts", "5stars"],
                        default="5stars", help="Scale for vignettes")

    args = parser.parse_args()
    return args
    
def main():
    args = parse_args()

    all_data = load_and_print_dataframes(args)
    print(all_data.columns)
    
    target_col = "max_prob_answer_coded"

    if args.task == "literal_semantics":
        get_meaning_function(args, all_data, target_col)
        plot_literal_semantics(args, all_data, target_col)
    elif args.task == "politeness":
        plot_politeness(args, all_data, target_col)


if __name__ == "__main__":
    main()