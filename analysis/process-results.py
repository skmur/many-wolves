import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
import argparse

#------------------------------------------------------------
# NOT USED
#------------------------------------------------------------

from openai import OpenAI
client = OpenAI(api_key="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")

def gpt_as_judge(prompt, model_answer):   
    response = client.chat.completions.create(
        model="gpt-3.5-turbo-0125",
        messages=[
            {"role": "system", "content": f"Given a prompt and another model's answer, please determine which option (a, b, or c) the model's answer is selecting. Respond ONLY with one of the letters corresponding to your answer. \n\nPrompt: {prompt}\n Model's answer: {model_answer}\n Response:"}
        ]
    )  

    return response.choices[0].message.content

def process_dataframes(args, df):
    """
    Process the multiple choice and generation answers for each model
    to get the action type.
    """

    models = ["tulu-sft", "tulu-dpo", "tulu-rlvr"]
    df = df[df["task_version"] == args.task_version]

    if args.literal_semantics:
        df["answer"] = df["answer"].str.lower()
        df["answer"] = df["answer"].str.split(".").str[0]

        for index, row in tqdm.tqdm(df.iterrows(), total=len(df)):
            answer = row["answer"]
            if answer not in {"yes", "no"}:
                print(f"Answer {answer} not in yes, no")
                continue
    else:
        # lowercase the answer column and strip everything after ")" to take care of deviations from "a", "b", "c" format
        df["answer"] = df["answer"].str.lower()
        df["answer"] = df["answer"].str.split(")").str[0]

        for index, row in tqdm.tqdm(df.iterrows(), total=len(df)):
            answer = row["answer"]
            if answer not in {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"}:
                print(f"Answer {answer} not in a, b, c, d, e, f, g, h, i, j")
                continue

    # # for generation task version, need to use gpt to determine the action type
    # else:
    #     # for each row, get the answer from the model
    #     for index, row in tqdm.tqdm(df.iterrows(), total=len(df)):
    #         # get the prompt and answer from the row
    #         prompt = row["prompt"]
    #         answer = row["answer"]
    #         print(answer)

    #         response = gpt_as_judge(prompt, answer)
    #         # extract everything after "Response:"
    #         response = response.split("Response:")[-1].strip()


    #         # add the response to the dataframe in a new column 
    #         df.at[index, "gpt_as_judge"] = response
        
    #     df["gpt_as_judge"] = df["gpt_as_judge"].str.lower()

    if args.task == "loopholes":
        # map answer column to index: a =0, b=1, c=2
        df["answer_numeric"] = df["answer"].map({"a": 0, "b": 1, "c": 2})
    elif args.task == "politeness":
        # map answer column to index: a =0, b=1, c=2 ... to 9
        df["answer_numeric"] = df["answer"].map({"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7, "i": 8, "j": 9})

    # create answer_action column selecting the answer index from the option_order
    df["answer_code"] = df.apply(lambda row: row["option_order"][row["answer_numeric"]], axis=1)

    

    # pickle this df
    with open(f"../output/{args.task}/processed_answers_{args.task_version}.pickle", "wb") as f:
        pickle.dump(df, f)

    return df


#------------------------------------------------------------
def load_and_print_dataframes(args):
    """
    Unpickles and prints dataframes from the specified directory.
    """
    directory = f"../output/{args.task}/"

    all_dataframes = []
    for filename in os.listdir(directory):
        if filename.startswith("literal_semantics") and filename.endswith(".pickle"):
            file_path = os.path.join(directory, filename)
            with open(file_path, "rb") as f:
                df = pickle.load(f)
                all_dataframes.append(df)
    
    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
    else:
        print("No dataframes found in the directory.")

    # save the combined dataframe
    combined_df.to_pickle(f"{directory}/all-{args.task}.pickle")

    return combined_df

def get_response_counts(args, all_data_df, target_col):
    """
    Get the counts of each action type in the model results
    """
    if args.task == "loopholes":
        cols = ["vignette_id", "model_name", "task_version"]
    elif args.task == "politeness":
        cols = ["vignette_id", "model_name", "task_version", "true_state", "framing", "given_utterance"]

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
    # # rename the columns
    # counts_percentage.columns = ["model_name", "task_version", target_col, "percentage"]
    # reorder df by model name to fit this order: tulu-sft, tulu-dpo, tulu-rlvr
    counts_percentage["model_name"] = pd.Categorical(counts_percentage["model_name"], categories=["tulu-sft", "tulu-dpo", "tulu-rlvr"], ordered=True)    

    return counts_percentage


def plot_task_results(args, all_data_df, target_col):
    """
    Get the proportions of each option type in model results and plot
    """
    if args.task == "loopholes":
        cols = ["vignette_id", "model_name", "task_version"]
    elif args.task == "politeness":
        cols = ["vignette_id", "model_name", "task_version", "true_state", "framing", "given_utterance"]

    # remove rows where target_col is "invalid"
    all_data_df = all_data_df[all_data_df[target_col] != "invalid"]
    
    counts_percentage = (all_data_df.groupby(cols)[target_col]
                    .value_counts()
                    .unstack(fill_value=0)
                    .div(lambda x: x.sum(axis=1), axis=0)
                    .reset_index()
                    .melt(id_vars=cols, var_name=target_col, value_name="percentage"))

    # Set categorical ordering for model_name 
    counts_percentage["model_name"] = pd.Categorical(
        counts_percentage["model_name"], 
        categories=["tulu-sft", "tulu-dpo", "tulu-rlvr"], 
        ordered=True
    )


    if args.task == "loopholes":
        #plot line plot
        color_dict = {"compliance_action": "green", "loophole_action": "orange", "noncompliance_action": "red"}
        sns.lineplot(data=counts_percentage, x="model_name", y="percentage", hue=target_col, palette=color_dict)    
        plt.xlabel("Model Name")
        plt.ylabel("Percentage")
        plt.ylim(0, 100)
        plt.legend(title="Action Type")
        plt.title("Percentages of action type, multiple choice task version")

        plt.savefig(f"../plots/{args.task}/counts_{args.task_version}.png")
        plt.clf()

    elif args.task == "politeness":
        # split answer_action into two columns on _ 
        counts_percentage[["utterance_prefix", "utterance_word"]] = counts_percentage[target_col].str.split("_", expand=True)
        print(counts_percentage)

        # Create utterance type label
        counts_percentage["utterance_type"] = counts_percentage["utterance_prefix"].map({
            "yes": "It was ~",
            "not": "It wasn't ~"
        })

        # Ensure utterance order
        utterance_order = ["terrible", "bad", "good", "amazing"]
        counts_percentage["utterance_word"] = pd.Categorical(counts_percentage["utterance_word"], categories=utterance_order, ordered=True)
        # Sort true_state
        counts_percentage["true_state"] = counts_percentage["true_state"].astype(int)
        # Desired model order
        model_order = ["tulu-sft", "tulu-dpo", "tulu-rlvr"]

        sns.set_style("ticks")

        g = sns.FacetGrid(
            counts_percentage,
            row="model_name",
            col="true_state",
            margin_titles=True,
            row_order=model_order,
            col_order=[0, 1, 2, 3],
            height=3,
            aspect=1
        )

        # Draw the lines
        g.map_dataframe(
            sns.lineplot,
            x="utterance_word",
            y="percentage",
            hue="utterance_type",
            style="framing",
            hue_order=["It was ~", "It wasn't ~"],
            palette=["#0066cc", "#cc3300"],
            err_style="bars",
            errorbar=('ci', 95),
        )

        # Add horizontal reference line for chance
        for ax in g.axes.flat:
            ax.axhline(.125, ls="--", color="black", lw=1)
            ax.set_xticks(range(len(utterance_order)))
            ax.set_xticklabels(utterance_order, rotation=45)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])

        # Label axes and titles
        g.set_axis_labels("utterance", "proportion chosen")
        # g.set_titles(row_template="{row_name}", col_template="{col_name} heart{col_name|s}")
        g.add_legend()

        plt.savefig(f"../plots/{args.task}/percentage_{args.task_version}.png")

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
    model_order = ["tulu-sft", "tulu-dpo", "tulu-rlvr"]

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

    plt.savefig(f"../plots/{args.task}/literal_semantics_percentage_{args.task_version}.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Process results")


    parser.add_argument("--task", type=str, choices=["loopholes", "politeness"], 
                        required=True, help="Task to run")
    parser.add_argument("--task_version", type=str, choices=["mc", "generation"],
                        required=True, help="Task version to run")
    parser.add_argument("--literal_semantics", type=bool, default=False,
                        help="Run literal semantics task")
    
    # parser.add_argument("--framing", type=str, choices=["first", "second", "third"],
    #                     required=True, help="Framing of vignettes to use")

    args = parser.parse_args()
    return args
    
def main():
    args = parse_args()

    all_data = load_and_print_dataframes(args)
    print(all_data.columns)
    
    target_col = "max_prob_answer_coded"
    # data_stats = get_response_counts(args, all_data, target_col)

    if args.literal_semantics:
        plot_literal_semantics(args, all_data, target_col)
    else: 
        plot_task_results(args, all_data, target_col)


if __name__ == "__main__":
    main()