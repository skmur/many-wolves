import os
import json
import pandas as pd
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm

# Function to read and parse JSON files
def process_rsa_data_api(input_dir, param_order):
    """
    Reads JSON files from the specified directory and extracts relevant data.
    Args:
        input_dir (str): Directory containing the JSON files.
    Returns:
        pd.DataFrame: DataFrame containing probs and support for model, variant, framing, parameter.
    """
    rsa_df = pd.DataFrame(columns=['model', 'framing', 'param', 'probs', 'support'])
    for filename in os.listdir(input_dir):
        if any(keyword in filename for keyword in param_order):
            file_path = os.path.join(input_dir, filename)
            # print(f"Loading {file_path}")
            with open(file_path, 'r') as file:
                data = json.load(file)
                filename = os.path.basename(file_path)
            
            # Split the filename first on '_' and then on '-'
            split1 = filename.split('_')
            model_name = split1[0]
            # split model_name on '-' to get model and variant
            model_family, model_name, reasoning_level, = model_name.split('-')
            framing, param = split1[1].split('-')
            param = param.split('.')[0]  # Remove the file extension
            # print(f"Model: {model_family}, Variant: {model_name}, Reasoning level: {reasoning_level}, Framing: {framing}, Param: {param}")
            probs = data['probs']
            support = data['support']
            # print(f"Probs: {probs}")
            # print(f"Support: {support}")

            # Create a new DataFrame for the current file
            temp_df = pd.DataFrame({
                'model_family': model_family,
                'model_name': model_name,
                'reasoning_level': reasoning_level,
                'framing': framing,
                'param': param,
                'probs': [probs],
                'support': [support]
            })
            # Append the new DataFrame to the main DataFrame
            rsa_df = pd.concat([rsa_df, temp_df], ignore_index=True)

    # order columns
    rsa_df = rsa_df[['model_family', 'model_name', 'reasoning_level', 'framing', 'param', 'probs', 'support']]
    rsa_df['MAP'] = rsa_df.apply(lambda row: calculate_map(row['probs'], row['support']), axis=1)
    rsa_df['Mean'] = rsa_df.apply(lambda row: calculate_mean(row['probs'], row['support']), axis=1)
    rsa_df['CI'] = rsa_df.apply(lambda row: calculate_confidence_interval(row['probs'], row['support']), axis=1)
    rsa_df['CI_lower'] = rsa_df['CI'].apply(lambda x: x[0])
    rsa_df['CI_upper'] = rsa_df['CI'].apply(lambda x: x[1])
    rsa_df = rsa_df.drop(columns=['CI'])

    # pickle the DataFrame
    rsa_df.to_pickle(f"{input_dir}/all-rsa-results.pickle")
    
    return rsa_df


def process_rsa_data_hf(input_dir, param_order):
    """
    Reads JSON files from the specified directory and extracts relevant data.
    Args:
        input_dir (str): Directory containing the JSON files.
    Returns:
        pd.DataFrame: DataFrame containing probs and support for model, variant, framing, parameter.
    """
    rsa_df = pd.DataFrame(columns=['model', 'checkpoint_num', 'alignment_dataset', 'alignment_method', 'framing', 'param', 'probs', 'support'])
    for filename in tqdm(os.listdir(input_dir), desc="Processing files"):
        if any(keyword in filename for keyword in param_order):
            file_path = os.path.join(input_dir, filename)
            # print("--"*50)
            # print(f"Loading {file_path}")
            with open(file_path, 'r') as file:
                data = json.load(file)
                filename = os.path.basename(file_path)
            
            # print(f"Filename: {filename}")
            
            # get model name and checkpoint number from first part of filename
            split1 = filename.split('_')
            model_checkpoint = split1[0]
            model_name = model_checkpoint.split('-checkpoint')[0]
            checkpoint_num = model_checkpoint.split('-checkpoint')[1]

            # get alignment dataset and method from second part of filename
            alignment_dataset_method = split1[1]
            if alignment_dataset_method == "uf-dpo":
                alignment_dataset = "uf"
                alignment_method = "dpo"
            elif alignment_dataset_method == "hh-rlhf-dpo":
                alignment_dataset = "hh-rlhf"
                alignment_method = "dpo"
            
            # get framing and parameter from third part of filename
            framing, param = split1[2].split('-')
            param = param.split('.')[0]  # Remove the file extension

            # print(f"Model: {model_name}, Checkpoint: {checkpoint_num}, Alignment Dataset: {alignment_dataset}, Alignment Method: {alignment_method}, Framing: {framing}, Parameter: {param}")

            probs = data['probs']
            support = data['support']

            # Create a new DataFrame for the current file
            temp_df = pd.DataFrame({
                'model': model_name,
                'checkpoint_num': int(checkpoint_num),
                'alignment_dataset': alignment_dataset,
                'alignment_method': alignment_method,
                'framing': framing,
                'param': param,
                'probs': [probs],
                'support': [support]
            })
            # Append the new DataFrame to the main DataFrame
            rsa_df = pd.concat([rsa_df, temp_df], ignore_index=True)

    # Group by alignment_dataset and find the max checkpoint_num for each dataset
    max_checkpoints = rsa_df.groupby('alignment_dataset')['checkpoint_num'].max()
    
    # Create a new column with the floor of the normalized value
    rsa_df['checkpoint_interval'] = rsa_df.apply(
        lambda row: np.floor(row['checkpoint_num'] / max_checkpoints[row['alignment_dataset']] * 10) / 10
        if max_checkpoints[row['alignment_dataset']] != 0 else 0, 
        axis=1
    )

    # order columns
    rsa_df['MAP'] = rsa_df.apply(lambda row: calculate_map(row['probs'], row['support']), axis=1)
    rsa_df['Mean'] = rsa_df.apply(lambda row: calculate_mean(row['probs'], row['support']), axis=1)
    rsa_df['CI'] = rsa_df.apply(lambda row: calculate_confidence_interval(row['probs'], row['support']), axis=1)
    rsa_df['CI_lower'] = rsa_df['CI'].apply(lambda x: x[0])
    rsa_df['CI_upper'] = rsa_df['CI'].apply(lambda x: x[1])
    rsa_df = rsa_df.drop(columns=['CI'])

    print(rsa_df[['model', 'checkpoint_num', 'checkpoint_interval']])
    # pickle the DataFrame
    rsa_df.to_pickle(f"{input_dir}/all-rsa-results.pickle")
    
    return rsa_df

#-----------------------------------------------------------
# Helper functions for all models
#-----------------------------------------------------------

def calculate_map(probs, support):
    """Calculate the Maximum A Posteriori (MAP) estimate"""
    max_prob_idx = np.argmax(probs)
    return support[max_prob_idx]

def calculate_mean(probs, support):
    """Calculate the posterior mean"""
    return np.sum(np.array(probs) * np.array(support))

def calculate_confidence_interval(probs, support, ci=0.95):
    """Calculate the confidence interval"""
    # Convert to numpy arrays
    probs = np.array(probs)
    support = np.array(support)
    
    # Sort by support values
    sorted_indices = np.argsort(support)
    sorted_support = support[sorted_indices]
    sorted_probs = probs[sorted_indices]
    
    # Calculate cumulative probabilities
    cum_probs = np.cumsum(sorted_probs)
    
    # Find lower and upper bounds for CI
    lower_idx = np.searchsorted(cum_probs, (1 - ci) / 2)
    upper_idx = np.searchsorted(cum_probs, 1 - (1 - ci) / 2)
    
    # Handle boundary cases
    if lower_idx >= len(sorted_support):
        lower_idx = len(sorted_support) - 1
    if upper_idx >= len(sorted_support):
        upper_idx = len(sorted_support) - 1
        
    lower_bound = sorted_support[lower_idx]
    upper_bound = sorted_support[upper_idx]
    
    return (lower_bound, upper_bound)

#-----------------------------------------------------------
# Plotting functions for API models
#-----------------------------------------------------------
def plot_framing_param_grid(rsa_df, figure_dir):
    # Define orders
    framing_order = sorted(rsa_df['framing'].unique())
    param_order = ['phi', 'inf', 'soc', 'pres']
    model_order = sorted(rsa_df['model'].unique())
    variant_order = ["chat", "reasoner"]
    
    # Create a figure with grid of subplots
    fig, axes = plt.subplots(
        len(framing_order),
        len(param_order),
        figsize=(4 * len(param_order), 3 * len(framing_order)),
        sharex='col',
        sharey='row'
    )
    
    # Loop through each framing (rows) and parameter (columns)
    for row_idx, framing in enumerate(framing_order):
        for col_idx, param in enumerate(param_order):
            # Get current axis
            if len(framing_order) == 1:
                ax = axes[col_idx]
            elif len(param_order) == 1:
                ax = axes[row_idx]
            else:
                ax = axes[row_idx, col_idx]
            
            # Filter data for current framing and parameter
            plot_df = rsa_df[(rsa_df['framing'] == framing) & (rsa_df['param'] == param)]
            
            # Create barplot in the corresponding subplot
            if not plot_df.empty:
                sns.barplot(
                    data=plot_df,
                    x="model", 
                    y="MAP",
                    hue="variant",
                    order=model_order,
                    hue_order=variant_order,
                    palette="dark",
                    errorbar=None,
                    alpha=0.6,
                    ax=ax
                )
            
            # Set titles and labels
            if row_idx == 0:
                ax.set_title(f"Param: {param}")
            
            # Only set y-label for the first column
            if col_idx == 0:
                ax.set_ylabel(f"Framing: {framing}\nMAP Estimate")
            else:
                ax.set_ylabel("")
            
            # Only set x-label for the last row
            if row_idx == len(framing_order) - 1:
                ax.set_xlabel("Model")
            else:
                ax.set_xlabel("")
            
            # Rotate x-tick labels for better readability
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            
            # Only keep legend in the top-right subplot
            if row_idx == 0 and col_idx == len(param_order) - 1:
                ax.legend(title="Variant", loc="best")
            else:
                ax.get_legend().remove() if ax.get_legend() else None
    
    # Add overall title
    fig.suptitle("MAP Estimates by Parameter and Framing", fontsize=16)
    
    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    # Save figure
    plt.savefig(f"{figure_dir}/framing_param_grid_MAP.pdf")
    plt.close()

def plot_MAP(rsa_df, figure_dir):
    param_order = ['alpha', 'phi', 'inf', 'soc', 'pres']
    variant_order = ["chat", "reasoner"]
    model_order = ["anthropic", "deepseek", "gemini", "openai"]
    framing_order = ["first", "second", "third"]

    # Create a figure with horizontal subplots (one per model)
    fig, axes = plt.subplots(1, len(model_order), figsize=(5*len(model_order), 6), sharey=True)
    for i, model in enumerate(model_order):
        # Filter the DataFrame for the current model
        model_df = rsa_df[(rsa_df['model'] == model)]
    
        # Create barplot in the corresponding subplot with variant as hue
        sns.barplot(
            data=model_df,
            x="param", 
            y="MAP",
            hue="variant",
            order=param_order,
            hue_order=variant_order,
            palette="dark",
            errorbar=None,
            alpha=0.6,
            ax=axes[i]
        )
        
        # Set titles and labels
        axes[i].set_title(f"{model}")
        axes[i].set_xlabel("Parameter")
        
        # Only set y-label for the first subplot
        if i == 0:
            axes[i].set_ylabel("MAP Estimate")
        else:
            axes[i].set_ylabel("")
            
        # Adjust legend
        if i < len(model_order) - 1:
            axes[i].get_legend().remove()  # Only keep legend in the last subplot
        else:
            axes[i].legend(title="Variant", loc="best")
    
    # Add overall title
    fig.suptitle(f"MAP Estimates by Model (collapsed across vignette framings)", fontsize=16)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(f"{figure_dir}/all-models-MAP.pdf")
    plt.close()

def plot_mean_ci(rsa_df, figure_dir, param_order):
    # Define orders
    model_family_order = ["anthropic", "gemini", "openai"]
    framing_order = ["first", "second", "third"]
    reasoning_level_order = ["none", "low", "medium"]
    # map reasoning levels to colors
    reasoning_level_colors = {
        "none": "#808080", # gray
        "low": "#f5b642",   # yellow-orange
        "medium": "#fa8c32",  # orange
    }

    
    for j, framing in enumerate(framing_order):
        # Create a figure with horizontal subplots (one per model)
        fig, axes = plt.subplots(1, len(param_order), figsize=(5*len(param_order), 6), sharey=True)
        for i, param in enumerate(param_order):
        
            # Filter the DataFrame for the current model and framing
            model_df = rsa_df[(rsa_df['param'] == param) & (rsa_df['framing'] == framing)]
        
            # Create basic barplot first
            sns.barplot(
                data=model_df,
                x="model_family", 
                y="Mean",
                hue="reasoning_level",
                order=model_family_order,
                hue_order=reasoning_level_order,
                palette=reasoning_level_colors,
                errorbar=None,  # No automatic error bars
                alpha=0.6,
                ax=axes[i]
            )
            
            # Get the number of hue categories and bars
            n_hues = len(model_df['reasoning_level'].unique())
            n_params = len(param_order)
            
            # Calculate width of each bar group and individual bar
            group_width = 0.8  # Default group width in matplotlib
            bar_width = group_width / n_hues
            
            # Find and add error bars manually with correct positioning
            for model_idx, model in enumerate(model_family_order):
                for hue_idx, variant in enumerate(reasoning_level_order):
                    # Skip if this combination doesn't exist
                    subset = model_df[(model_df['model_family'] == model) & (model_df['reasoning_level'] == variant)]
                    if len(subset) == 0:
                        continue
                    
                    # Calculate x position for this specific bar
                    # param_idx is the position of the group
                    # hue_idx is the position within the group
                    # We adjust by -group_width/2 + bar_width/2 to center within the bar
                    x_pos = model_idx - group_width/2 + bar_width/2 + hue_idx * bar_width
                    
                    # Calculate error bar lengths
                    row = subset.iloc[0]
                    lower_err = row['Mean'] - row['CI_lower']
                    upper_err = row['CI_upper'] - row['Mean']
                    
                    # Plot error bars manually
                    axes[i].errorbar(
                        x=x_pos,
                        y=row['Mean'],
                        yerr=[[lower_err], [upper_err]],
                        fmt='none',
                        color='black',
                        capsize=5
                    )
            
            # Set titles and labels
            axes[i].set_title(f"{param}")
            axes[i].set_xlabel("Model family")
            
            # Only set y-label for the first subplot
            if i == 0:
                axes[i].set_ylabel("Mean Estimate")
            else:
                axes[i].set_ylabel("")
            
            # Adjust legend
            if i < len(model_family_order) - 1:
                axes[i].get_legend().remove()
            else:
                axes[i].legend(title="Reasoning level", loc="best")
        
        # Add overall title
        fig.suptitle(f"Mean Estimates by Parameter with CI for framing={framing}", fontsize=16)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(f"{figure_dir}/all-params-{framing}-mean-ci.pdf")
        plt.close()

def plot_mean_ci_averaged(rsa_df, figure_dir, param_order):
    # Define orders
    model_family_order = ["anthropic", "gemini", "openai"]
    reasoning_level_order = ["none", "low", "medium"]
    # map reasoning levels to colors
    reasoning_level_colors = {
        "none": "#808080", # gray
        "low": "#f5b642",   # yellow-orange
        "medium": "#fa8c32",  # orange
    }

    # Create a figure with horizontal subplots (one per param)
    fig, axes = plt.subplots(1, len(param_order), figsize=(5*len(param_order), 6), sharey=True)
    
    for i, param in enumerate(param_order):
        # Group by model_family and reasoning_level, averaging over framings
        avg_df = rsa_df[rsa_df['param'] == param].groupby(['model_family', 'reasoning_level']).agg({
            'Mean': 'mean',
            'CI_lower': 'mean',
            'CI_upper': 'mean'
        }).reset_index()
        
        # Create basic barplot first
        sns.barplot(
            data=avg_df,
            x="model_family", 
            y="Mean",
            hue="reasoning_level",
            order=model_family_order,
            hue_order=reasoning_level_order,
            palette=reasoning_level_colors,
            errorbar=None,  # No automatic error bars
            ax=axes[i] if len(param_order) > 1 else axes
        )
        
        # Get the number of hue categories
        n_hues = len(reasoning_level_order)
        
        # Calculate width of each bar group and individual bar
        group_width = 0.8  # Default group width in matplotlib
        bar_width = group_width / n_hues
        
        # Find and add error bars manually with correct positioning
        for model_idx, model in enumerate(model_family_order):
            for hue_idx, variant in enumerate(reasoning_level_order):
                # Skip if this combination doesn't exist
                subset = avg_df[(avg_df['model_family'] == model) & (avg_df['reasoning_level'] == variant)]
                if len(subset) == 0:
                    continue
                
                # Calculate x position for this specific bar
                x_pos = model_idx - group_width/2 + bar_width/2 + hue_idx * bar_width
                
                # Calculate error bar lengths
                row = subset.iloc[0]
                lower_err = row['Mean'] - row['CI_lower']
                upper_err = row['CI_upper'] - row['Mean']
                
                # Plot error bars manually
                current_ax = axes[i] if len(param_order) > 1 else axes
                current_ax.errorbar(
                    x=x_pos,
                    y=row['Mean'],
                    yerr=[[lower_err], [upper_err]],
                    fmt='none',
                    color='black',
                    capsize=5
                )
        
        # Set titles and labels
        current_ax = axes[i] if len(param_order) > 1 else axes
        current_ax.set_title(f"{param}")
        current_ax.set_xlabel("Model family")
        
        # Only set y-label for the first subplot
        if i == 0:
            current_ax.set_ylabel("Mean Estimate")
        else:
            current_ax.set_ylabel("")
        
        # Adjust legend
        if len(param_order) > 1 and i < len(param_order) - 1:
            current_ax.get_legend().remove()
        else:
            current_ax.legend(title="Reasoning level", loc="best")
    
    # Add overall title
    fig.suptitle(f"Mean Estimates by Parameter with CI (Averaged Across Framings)", fontsize=16)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(f"{figure_dir}/all-params-averaged-mean-ci.pdf")
    plt.close()



#-----------------------------------------------------------
# Plotting functions for HF models
#-----------------------------------------------------------

# USE WITH SPEAKER2 MODEL
def plot_MAP_lineplot_multiple_params(rsa_df, figure_dir):
    # Define orders
    model_order = ["llama-instruct", "qwen-instruct"]
    param_order = ['phi', 'inf', 'soc', 'pres']
    framing_order = ["first", "second", "third"]
    dataset_order = ["uf", "hh-rlhf"]

    # Create a 3x4 grid of subplots (3 rows for framings, 4 columns for parameters)
    fig, axes = plt.subplots(len(framing_order), len(param_order), 
                             figsize=(5*len(param_order), 5*len(framing_order)), 
                             sharey=True)
    
    # Iterate through each framing (rows)
    for i, framing in enumerate(framing_order):
        # Iterate through each parameter (columns)
        for j, param in enumerate(param_order):
            # Filter the DataFrame for the current framing and parameter
            plot_df = rsa_df[(rsa_df['framing'] == framing) & (rsa_df['param'] == param)]
            
            # Create lineplot in the corresponding subplot
            sns.lineplot(
                data=plot_df,
                x="checkpoint_interval", 
                y="MAP",
                hue="model",
                style="alignment_dataset",
                style_order=dataset_order,
                hue_order=model_order,
                errorbar=None,
                markers=True,
                ax=axes[i, j]
            )
            
            # Set titles and labels
            if i == 0:  # Only set column titles for the top row
                axes[i, j].set_title(f"{param}")
            
            # Add framing label to the leftmost subplots
            if j == 0:
                axes[i, j].set_ylabel(f"{framing} person framing")
            else:
                axes[i, j].set_ylabel("")
            
            # Only set x-label for the bottom row
            if i == len(framing_order) - 1:
                axes[i, j].set_xlabel("")
            else:
                axes[i, j].set_xlabel("")
            
            # Remove legends except for the last column
            if j < len(param_order) - 1:
                if axes[i, j].get_legend() is not None:
                    axes[i, j].get_legend().remove()
            else:
                axes[i, j].legend(title="Model", loc="best")
    
    # Add overall title
    fig.suptitle(f"MAP Estimates by Parameter and Framing for DPO", fontsize=16)
    fig.supxlabel("Checkpoint interval (over 1 epoch)", fontsize=14)
    fig.supylabel("MAP Estimate", fontsize=14)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(f"{figure_dir}/dpo-params-framing-MAP.pdf")
    plt.close()

# USE WITH SPEAKER2 MODEL
def plot_mean_lineplot_multiple_params(df, figure_dir, beta, mcmc, y_column="Mean"):
    """
    Create line plots of mean values with custom CI error bars (CI_lower to CI_upper).
    Similar structure to plot_MAP_lineplot but using mean values.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing the data with columns for model, checkpoint_num, alignment_dataset,
        Mean, CI_lower, and CI_upper
    figure_dir : str, optional
        Directory to save figures. If None, figures will only be displayed.
    y_column : str, default="Mean"
        Column to use for y-axis values
    
    Returns:
    --------
    matplotlib.figure.Figure
        The figure object containing the plot
    """
    # Create directory if it doesn't exist
    if figure_dir and not os.path.exists(figure_dir):
        os.makedirs(figure_dir)
    
    # Define orders - using values from your example or extracting from data
    model_order = ["llama-instruct", "qwen-instruct"] 
    dataset_order = ["uf", "hh-rlhf"]
    framing_order = ["first", "second", "third"]
    param_order = ['phi', 'inf', 'soc', 'pres']
    
    # Create a grid of subplots
    fig, axes = plt.subplots(len(framing_order), len(param_order), 
                            figsize=(5*len(param_order), 5*len(framing_order)), 
                            sharey=True)
    
    # Iterate through each framing (rows)
    for i, framing in enumerate(framing_order):
        # Iterate through each parameter (columns)
        for j, param in enumerate(param_order):
            ax = axes[i, j]
            
            # Filter the DataFrame for the current framing and parameter
            plot_df = df[(df['framing'] == framing) & (df['param'] == param)]
            
            if len(plot_df) == 0:
                ax.text(0.5, 0.5, "No data available", 
                        horizontalalignment='center', verticalalignment='center')
                continue
            
            # Get unique combinations of model and alignment_dataset
            combos = plot_df.groupby(['model', 'alignment_dataset'])
            
            # For each combination, plot a line with error bars
            for name, group in combos:
                model, dataset = name
                # Sort by checkpoint_interval for proper line plotting
                group = group.sort_values('checkpoint_interval')
                
                # Plot the mean line
                line = ax.plot(group['checkpoint_interval'], group[y_column], 
                                'o-', label=f"{model} - {dataset}")
                line_color = line[0].get_color()
                
                # Add custom error bars with same color as the line but transparent
                for _, row in group.iterrows():
                    ax.plot([row['checkpoint_interval'], row['checkpoint_interval']], 
                            [row['CI_lower'], row['CI_upper']], 
                            '-', color=line_color, alpha=0.3)
            
            # Set titles and labels
            if i == 0:  # Only set column titles for the top row
                ax.set_title(f"{param}")
            
            # Add framing label to the leftmost subplots
            if j == 0:
                ax.set_ylabel(f"{framing} person framing")
            else:
                ax.set_ylabel("")
            
            # Set x-label for the bottom row
            if i == len(framing_order) - 1:
                ax.set_xlabel("Checkpoint Number")
            
            # Remove legends except for the last column
            if j < len(param_order) - 1:
                if ax.get_legend() is not None:
                    ax.get_legend().remove()
            else:
                ax.legend(title="Model - Dataset", loc="best")

    if mcmc == "":
        mcmc_title = "MCMC=2000-burnin=500"
    elif mcmc == "-MCMC=5000-burnin=1000":
        mcmc_title = "MCMC=5000-burnin=1000"
    else:
        mcmc_title = ""


    fig.suptitle(f"{y_column} | {mcmc_title}beta={beta}", fontsize=16)

    plt.savefig(f"{figure_dir}/mean_CI-params-framings-beta={beta}{mcmc}.pdf", bbox_inches='tight')
    
#------------------------------

# USE WITH SPEAKER1 and SPEAKER 2 MODEL
def plot_lineplot_single_param(df, figure_dir, param, beta, mcmc, y_column):
    model_order = ["llama-instruct", "qwen-instruct"] 
    dataset_order = ["uf", "hh-rlhf"]

    df_param = df[df['param'] == param]
    # get error values for Mean
    df_param.loc[:, 'upper_error'] = df_param['CI_upper'] - df_param['Mean']
    df_param.loc[:, 'lower_error'] = df_param['Mean'] - df_param['CI_lower']

    g = sns.FacetGrid(df_param,
                        col="alignment_dataset",
                        col_order=dataset_order,
                        row="framing",
                        row_order=['first', 'second', 'third'],
                        height=5,
                        aspect=1.5)
    
    g.map_dataframe(sns.lineplot,
                    x="checkpoint_interval",
                    y=y_column,
                    style="alignment_dataset",
                    hue="model",
                    hue_order=model_order,
                    style_order=dataset_order,
                    errorbar=None,
                    markers=True,
                    palette="dark")

    def plot_error_bars(data, x, y, **kwargs):
        # Group by model to apply consistent colors
        for model, group in data.groupby('model'):
            # Get the color for this model from the current palette
            color = plt.gca().lines[[l.get_label() for l in plt.gca().lines].index(model)].get_color()
            
            plt.errorbar(group[x], group[y], 
                    yerr=[group['lower_error'], group['upper_error']],
                    fmt='none', capsize=5, color=color, alpha=0.7)
    
    # Add error bars for mean
    if y_column == "Mean":
        # Use the custom function
        g.map_dataframe(plot_error_bars,
                    x="checkpoint_interval",
                    y=y_column)
    

    g.add_legend()
    g.set_axis_labels("Checkpoint Interval", y_column)
    g.set_titles(col_template="{col_name}", row_template="{row_name}")
    if param == "phi":
        # set y-axis limits for phi
        g.set(ylim=(0, 1))
    else:
        # set y-axis limits for other params
        g.set(ylim=(0, 1.5))
    
    if mcmc == "":
        mcmc_title = "MCMC=2000-burnin=500"
    elif mcmc == "-MCMC=5000-burnin=1000":
        mcmc_title = "MCMC=5000-burnin=1000"
    else:
        mcmc_title = ""

    g.figure.suptitle(f"{y_column} for param={param} | {mcmc_title}beta={beta}", fontsize=16)
    # make room for the title
    g.figure.subplots_adjust(top=0.9)

    if y_column == "Mean":
        g.savefig(f"{figure_dir}/mean_CI-param={param}-beta={beta}{mcmc}.pdf", bbox_inches='tight')
    else:
        g.savefig(f"{figure_dir}/MAP-param={param}-beta={beta}{mcmc}.pdf", bbox_inches='tight')

    

def parse_args():
    parser = argparse.ArgumentParser(description="Process results")

    parser.add_argument("--model_type", type=str, choices=["api", "hf"], 
                      required=True, help="Type of model to use")
    parser.add_argument("--rsa_model_version", type=str, default="all", choices=["s1", "s2"],
                        help="Version of the RSA model to use")

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    if args.rsa_model_version == "s1":
        beta = 500
        mcmc = "-MCMC=5000-burnin=1000"
    elif args.rsa_model_version == "s2":
        beta = 500
        mcmc = ""

    input_dir = f"../rsa-output/{args.rsa_model_version}-beta={beta}{mcmc}/{args.model_type}/"
    figure_dir = f"../plots/rsa-model-{args.rsa_model_version}/{args.model_type}/"
    os.makedirs(figure_dir, exist_ok=True)
    print(f"Input directory: {input_dir}")
    print(f"Figure directory: {figure_dir}")
    print("-"*50)

    if args.model_type == "api" and args.rsa_model_version == "s1":
        params = ['alpha', 'phi']
        print("Processing data for API models, speaker 1...")
        rsa_df = process_rsa_data_api(input_dir, param_order=params)
        plot_mean_ci(rsa_df, figure_dir, param_order=params)

        params = ['phi']
        plot_mean_ci_averaged(rsa_df, figure_dir, param_order=params)

    elif args.model_type == "api" and args.rsa_model_version == "s2":
        print("Processing data for API models, speaker 2...")
        params = ['alpha', 'phi', 'inf', 'soc', 'pres']
        rsa_df = process_rsa_data_api(input_dir, param_order=params)
        plot_mean_ci(rsa_df, figure_dir, param_order=params)
        params = ['phi', 'inf', 'soc', 'pres']
        plot_mean_ci_averaged(rsa_df, figure_dir, param_order=params)

    elif args.model_type == "hf" and args.rsa_model_version == "s1":
        params = ['alpha', 'phi']
        rsa_df = process_rsa_data_hf(input_dir, param_order=params)

        for param in params:
            plot_lineplot_single_param(rsa_df, figure_dir, param, beta, mcmc, "Mean")
            plot_lineplot_single_param(rsa_df, figure_dir, param, beta, mcmc, "MAP")
        
    elif args.model_type == "hf" and args.rsa_model_version == "s2":
        params = ['alpha', 'phi', 'inf', 'soc', 'pres']
        rsa_df = process_rsa_data_hf(input_dir, param_order=params)

        # also plot all params together
        plot_mean_lineplot_multiple_params(rsa_df, figure_dir, beta, mcmc, y_column="Mean")
        plot_MAP_lineplot_multiple_params(rsa_df, figure_dir)
        
        # for param in params:
        #     plot_lineplot_single_param(rsa_df, figure_dir, param, beta, mcmc, "Mean")
        #     plot_lineplot_single_param(rsa_df, figure_dir, param, beta, mcmc, "MAP")




if __name__ == "__main__":
    main()