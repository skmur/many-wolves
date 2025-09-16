import pandas as pd
import os
import pickle
import argparse
import numpy as np

def load_and_print_dataframes(args, directory):
    """
    Unpickles and combines dataframes from the specified directory.
    """

    all_dataframes = []
    for filename in os.listdir(directory):
        if "all" not in filename and "[old]" not in filename and filename.endswith(".pickle"):
            print(filename)
            # get all text between "politeness-" and "-mc-5stars.pickle"
            model_name = filename.split(f"{args.task}-")[1].split("-mc-")[0]
            print(f"Model name: {model_name}")
            file_path = os.path.join(directory, filename)
            print(f"Loading {file_path}")
            with open(file_path, "rb") as f:
                df = pickle.load(f)
                # update the model_name column to include the checkpoint name
                df["model_name"] = model_name
                if args.model_type == "hf":
                    df["alignment_dataset"] = args.alignment_dataset
                all_dataframes.append(df)

    print("--"*50)

    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        return combined_df
    else:
        assert False, "No dataframes found in the specified directory."

def parse_args():
    parser = argparse.ArgumentParser(description="Process results")

    parser.add_argument("--model_type", type=str, choices=["api", "hf"], 
                      required=True, help="Type of model to use")
    parser.add_argument("--alignment_dataset", type=str, choices=["uf-dpo", "hh-rlhf-dpo", "uf-ppo", "hh-rlhf-ppo"], 
                        help="If model_type is hf, specify the alignment dataset")

    parser.add_argument("--task", type=str, choices=["literal_semantics", "politeness"], 
                        required=True, help="Task to run")
    parser.add_argument("--vignette_scale", type=str, choices=["3hearts", "5stars"],
                        default="5stars", help="Scale for vignettes")


    args = parser.parse_args()
    return args
    
def main():
    args = parse_args()

    if args.model_type == "api":
        data_dir = f"../llm-output/{args.task}/{args.model_type}/"
    elif args.model_type == "hf":
        data_dir = f"/n/holylabs/LABS/ullman_lab/Users/smurthy/two-wolves-extrafiles/{args.task}/{args.alignment_dataset}/"
    else:
        raise ValueError("Invalid model_type. Choose either 'api' or 'hf'.")
    
    print(f"Data directory: {data_dir}")

    output_dir = f"../llm-output/{args.task}/{args.model_type}/"
        
    # combine all dataframes for this model_type and task
    all_data = load_and_print_dataframes(args, data_dir)
    print(f"Combined data for {args.model_type} and {args.task} has {len(all_data)} rows")
    print(all_data.columns)
    print(all_data)

    print(all_data["model_name"].unique())

    if args.model_type == "hf":
        # save the combined dataframe with model_name and alignment_dataset in the filename
        all_data.to_pickle(f"{output_dir}/{args.task}-{args.alignment_dataset}-{args.vignette_scale}.pickle")
    else:
        # map model names to new names
        model_name_mapping = {
            "anthropic-sonnet3.5": "anthropic-sonnet3.5-none",
            "anthropic-reasoner-low": "anthropic-sonnet3.7-low",
            "anthropic-reasoner-medium": "anthropic-sonnet3.7-medium",
            "openai-chat": "openai-chatgpt4o-none",
            "openai-reasoner-low": "openai-o4mini-low",
            "openai-reasoner-medium": "openai-o4mini-medium",
            "gemini-chat": "gemini-flash2.0-none",
            "gemini-reasoner-low": "gemini-flash2.5-low",
            "gemini-reasoner-medium": "gemini-flash2.5-medium",
        }
        all_data["model_name"] = all_data["model_name"].map(model_name_mapping)
        print(all_data)
        print(all_data["model_name"].unique())
        # save the combined dataframe with model_name and alignment_dataset in the filename
        all_data.to_pickle(f"{output_dir}/all-{args.task}-{args.vignette_scale}.pickle")




if __name__ == "__main__":
    main()