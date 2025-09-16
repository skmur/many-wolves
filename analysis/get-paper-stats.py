import pandas as pd
from statsmodels.formula.api import mixedlm
from scipy.stats import ttest_ind

# load data
df = pd.read_csv('speaker2_fit_summary_api_models.csv')
# print type of each column
print(df.dtypes)


# Find all columns with '_mean' and extract parameter names
param_columns = [col for col in df.columns if '_mean' in col]
parameter_names = [col.split('_mean')[0] for col in param_columns]
print(f"Identified parameters: {parameter_names}")

# Restructure the data into long format
long_data = []

for _, row in df.iterrows():
    for param in parameter_names:
        # Extract values for this parameter
        mean_value = row[f"{param}_mean"]
        hdi_lower = row[f"{param}_hdi_2.5%"]
        hdi_upper = row[f"{param}_hdi_97.5%"]

        # split row['llm_method_framing_combo'] on the underscore and get the last two elements
        modelfamily_path = row['llm_method_framing_combo'].split('_')[0]
        model_path = row['llm_method_framing_combo'].split('-')[1]

        # Create a new row for the long format
        new_row = {
            'model_family': row['llm_base'],
            'model_path': model_path,
            'reasoning_effort': row['reasoning'],
            'framing': row['framing'],
            'parameter': param,
            'mean_value': mean_value,
            'hdi_lower': hdi_lower,
            'hdi_upper': hdi_upper
        }
        long_data.append(new_row)

# Create the long format dataframe
df_long = pd.DataFrame(long_data)
print(df_long)

# REPORT ALPHA FOR CLOSED MODELS: group by framing and get average of the mean_value, hdi_lower, hdi_upper
df_grouped = df_long.groupby(['model_family', 'reasoning_effort', 'parameter']).agg(
    mean_value=('mean_value', 'mean'),
    hdi_lower=('hdi_lower', 'mean'),
    hdi_upper=('hdi_upper', 'mean')
).reset_index()
print(df_grouped)


# run t-test 

for model_family in df_long['model_family'].unique():
    for parameter in df_long['parameter'].unique():
        # Filter the dataframe for the current model family and parameter
        df_filtered = df_long[(df_long['model_family'] == model_family) & (df_long['parameter'] == parameter)]
        
        # Check if there are at least two groups to compare
        if len(df_filtered) >= 2:
            # Perform t-test
            group1 = df_filtered[df_filtered['reasoning_effort'] == 'none']['mean_value']
            group2 = df_filtered[df_filtered['reasoning_effort'] == 'low']['mean_value']
            
            t_stat, p_val = ttest_ind(group1, group2, equal_var=False)  # Welch’s t-test
            print(f"Model: {model_family}, Parameter: {parameter}, t = {t_stat:.2f}, p = {p_val:.3f}")


