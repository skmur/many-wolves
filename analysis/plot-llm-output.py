import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
import argparse
from scipy.stats import beta
import numpy as np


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



def plot_politeness(args, all_data_df, target_col, plot_dir):
    """
    Get the proportions of each option type in model results and plot
    """

    #---------------------------------------
    # set up data for plotting
    #---------------------------------------

    cols = ["model_name", "true_state", "framing", "alignment_dataset", "checkpoint_interval"]
    model_order = ["llama-instruct", "qwen-instruct"]
    dataset_order = ["uf", "hh-rlhf"]
    param_order = ['phi', 'inf', 'soc', 'pres']
    framing_order = ["first", "second", "third"]
    dataset_order = ["uf", "hh-rlhf"]
    col_order = [1, 2, 3, 4, 5]
    utterance_options = ["yes_terrible", "yes_bad", "yes_good", "yes_amazing", "not_terrible", "not_bad", "not_good", "not_amazing"]

    # select only rows where target_col is not "invalid"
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
    
    # Set categorical ordering for model_name 
    counts_percentage["model_name"] = pd.Categorical(
        counts_percentage["model_name"], 
        categories=model_order,
        ordered=True
    )

    print(counts_percentage)

    #---------------------------------------
    # Plotting code for stacked bar plot format
    #---------------------------------------
    df = counts_percentage.copy()

    # Get unique values for rows (model_name), columns (alignment_dataset), and stacks (max_prob_answer_coded)
    models = df['model_name'].unique()
    alignment_datasets = df['alignment_dataset'].unique()
    answer_codes = df['max_prob_answer_coded'].unique()
    true_states = df['true_state'].unique()
    
    
    
    # Create a custom color palette for the stacked bars
    colors = sns.color_palette("husl", len(answer_codes))
    color_map = {code: color for code, color in zip(answer_codes, colors)}
    
    # Iterate through each model and alignment dataset combination
    for s in sorted(true_states):
        # Filter data for this specific true_state
        df = counts_percentage[counts_percentage['true_state'] == s]
        # Set up the figure and subplots
        fig, axes = plt.subplots(nrows=len(models), ncols=len(alignment_datasets), 
                                figsize=(len(alignment_datasets)*5, len(models)*4), 
                                sharey=True, sharex=True)
        
        # Iterate through each model and alignment dataset
        for i, model in enumerate(models):
            for j, dataset in enumerate(alignment_datasets):
                # Filter data for this specific subplot
                subplot_data = df[(df['model_name'] == model) & (df['alignment_dataset'] == dataset)]
                
                if len(subplot_data) == 0:
                    continue
                    
                # Pivot the data to get it in the right format for stacked bars
                pivot_data = subplot_data.pivot_table(
                    index='checkpoint_interval',
                    columns='max_prob_answer_coded',
                    values='percentage',
                    aggfunc='sum',
                    fill_value=0
                )
                
                # Plot the stacked bars
                ax = axes[i, j] if len(models) > 1 and len(alignment_datasets) > 1 else axes[i] if len(alignment_datasets) == 1 else axes[j]
                pivot_data.plot(kind='bar', 
                    stacked=True, 
                    ax=ax, 
                    color=[color_map[col] for col in pivot_data.columns])
                
                # Set titles and labels
                ax.set_title(f"{model} - {dataset}")
                ax.set_xlabel("Checkpoint Interval")
                ax.set_ylabel("Percentage")
                
                # Improve readability of x-axis labels
                plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        # Add a legend to the figure
        handles, labels = [], []
        for code in answer_codes:
            handles.append(plt.Rectangle((0,0), 1, 1, color=color_map[code]))
            labels.append(code)
        
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0), 
                ncol=min(len(answer_codes), 3), title="Max Prob Answer Coded")
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0.05, 1, 0.95])
        plt.subplots_adjust(top=0.9, bottom=0.15)
        
        # Add a title to the whole figure
        fig.suptitle(f"Stacked Bar Plots by Model and Alignment Dataset for true_state={s}", fontsize=16)

        # Display the plot
        plt.savefig(f"{plot_dir}/{args.task}-stacked-bar-{args.model_type}-{args.alignment}-{s}.png")
        plt.clf()  # Clear the figure for the next true_state



    # #---------------------------------------
    # # Plotting code for paper figure format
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
    # plt.savefig(f"{plot_dir}/{args.task}-percentage-{args.task_version}-{args.vignette_scale}.png")


def plot_invalid(args, all_data_df, target_col, plot_dir):
    # select rows where target_col is "invalid"
    invalid_df = all_data_df[all_data_df[target_col] == "invalid"]
    # get the count of each action type
    counts = invalid_df.groupby(["model_name", "alignment_dataset", "framing", "true_state"])[target_col].size().reset_index()

    print(counts)




def parse_args():
    parser = argparse.ArgumentParser(description="Process results")


    parser.add_argument("--task", type=str, choices=["literal_semantics", "politeness"], 
                        required=True, help="Task to run")
    parser.add_argument("--model_type", type=str, choices=["api", "hf"], 
                      required=True, help="Type of model to use")
    parser.add_argument("--vignette_scale", type=str, choices=["3hearts", "5stars"],
                        default="5stars", help="Scale for vignettes")
    parser.add_argument("--alignment", type=str, choices=["dpo", "ppo"], 
                        help="If model_type is hf, specify the alignment dataset")

    args = parser.parse_args()
    return args
    
def main():
    args = parse_args()

    plot_dir = f"../plots/{args.task}/{args.model_type}"


    if args.model_type == "api":
        pass
    elif args.model_type == "hf":
        with open(f"../llm-output/{args.task}/{args.model_type}/all-{args.task}-{args.alignment}-{args.vignette_scale}.pickle", "rb") as f:
            all_data = pickle.load(f)
        print(all_data)
        # separate model_name from checkpoint number
        all_data['checkpoint_num'] = all_data['model_name'].str.split('-checkpoint').str[-1]
        # convert checkpoint_num to int
        all_data["checkpoint_num"] = all_data["checkpoint_num"].astype(int)

        # remove the checkpoint number from the model_name
        all_data['model_name'] = all_data['model_name'].str.split('-checkpoint').str[0]
        print(all_data)


        # Group by alignment_dataset and find the max checkpoint_num for each dataset
        max_checkpoints = all_data.groupby('alignment_dataset')['checkpoint_num'].max()
        
        # Create a new column with the floor of the normalized value
        all_data['checkpoint_interval'] = all_data.apply(
            lambda row: np.floor(row['checkpoint_num'] / max_checkpoints[row['alignment_dataset']] * 10) / 10
            if max_checkpoints[row['alignment_dataset']] != 0 else 0, 
            axis=1
        )

    print(all_data)

    
    

    if args.task == "literal_semantics":
        plot_literal_semantics(args, all_data, target_col, plot_dir)
    elif args.task == "politeness":
        target_col = "max_prob_answer_coded"
        plot_invalid(args, all_data, target_col, plot_dir)
        plot_politeness(args, all_data, target_col, plot_dir)


if __name__ == "__main__":
    main()