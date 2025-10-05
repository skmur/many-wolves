import numpy as np
import arviz
import json
import pandas as pd
import os.path
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'Arial'
import matplotlib.lines as mlines
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.special import softmax
import scipy.stats
from viz_util import lighten_color
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-p", "--presave", action="store_true", help="Use presaved csv file of params.")

args = parser.parse_args()

DIR_PATH = 'compiled-llm-output-forRSA/additional'

# Load utterance choice proprotion data
utt_dists_all_closed_model_test_split = json.load(open(os.path.join(DIR_PATH, '[test]-all-politeness-5stars-goal_condition-forRSA.json')))

llm_framing_combos_closed_model = sorted(list(utt_dists_all_closed_model_test_split.keys()))

if args.presave:
    print('Use presaved summaries of inferred parameters for API models.')
    df_api = pd.read_csv('speaker2_fit_summary_api_models_with_goal_conditions.csv')
else:
    # Summarize model fit results
    print('Summarizing model fit statistics...')
    df_api = []

    var_name_list = ['alpha', 'phi', 'weight']

    for llm_framing_combo in llm_framing_combos_closed_model: 
        llm_model, framing, goal_condition = llm_framing_combo.split('_')
        llm_base = llm_model.split('-')[0]
        reasoning = llm_model.split('-')[-1]
        if reasoning == 'chat':
            reasoning = 'none'
        model_fit_path = 'stan_model/model_fit/additional/speaker2/api/speaker2_{}.nc'.format(llm_framing_combo)
        model_fit = arviz.from_netcdf(model_fit_path)
        
        summary = arviz.summary(model_fit, var_names=var_name_list, hdi_prob=0.95)
        
        df_api.append([llm_framing_combo, llm_base, reasoning, framing, goal_condition, summary['mean']['alpha'], summary['hdi_2.5%']['alpha'], summary['hdi_97.5%']['alpha'],
                   summary['mean']['phi'], summary['hdi_2.5%']['phi'], summary['hdi_97.5%']['phi'],
                summary['mean']['weight[0]'], summary['hdi_2.5%']['weight[0]'], summary['hdi_97.5%']['weight[0]'],
                   summary['mean']['weight[1]'], summary['hdi_2.5%']['weight[1]'], summary['hdi_97.5%']['weight[1]'],
                   summary['mean']['weight[2]'], summary['hdi_2.5%']['weight[2]'], summary['hdi_97.5%']['weight[2]'],
                      ])
        
    df_api = pd.DataFrame(df_api, columns=['llm_framing_goal_combo', 'llm_base', 'reasoning', 'framing', 'goal_condition', 'alpha_mean', 'alpha_hdi_2.5%', 'alpha_hdi_97.5%',
                                  'phi_mean', 'phi_hdi_2.5%', 'phi_hdi_97.5%', 
                                   'weight_inf_mean', 'weight_inf_hdi_2.5%', 'weight_inf_hdi_97.5%', 
                                   'weight_soc_mean', 'weight_soc_hdi_2.5%', 'weight_soc_hdi_97.5%', 
                                   'weight_pre_mean', 'weight_pre_hdi_2.5%', 'weight_pre_hdi_97.5%',
                                          ])
    print('Summarization completed.')


# Bar plot (effects of goal conditioning)
weight_names = ['weight_inf', 'weight_soc', 'weight_pre', 'phi']

api_models = ['anthropic', 'gemini', 'openai']

goal_conditions = ['none', 'informative', 'social', 'both']
goal_colors = ['gray', '#0099CC', '#FF6666', '#997A8F']
goal_condition2color = dict(zip(goal_conditions, goal_colors))

reasonings = ['none', 'low', 'medium']

human_exp_conds = ['informative', 'social',  'both']
human_params = {
    'both': {'weight_inf':0.36, 'weight_soc':0.11, 'weight_pre':0.54, 'phi': 0.36},
    'informative': {'weight_inf':0.36, 'weight_soc':0.02, 'weight_pre':0.62, 'phi': 0.49},
    'social': {'weight_inf':0.25, 'weight_soc':0.31, 'weight_pre':0.44, 'phi': 0.37},
}

titles = [
        'Information utility ' + r'$\omega_{inf}$', 
        'Social utility ' + r'$\omega_{soc}$',
        'Presentational utility ' + r'$\omega_{pre}$',
        'Projected mixture of inf and soc '+r'$\phi$',
]

fig, axes = plt.subplots(2, 2, figsize=(10, 5), sharey=True)

for weight_idx, weight_name in enumerate(weight_names):
    row_idx = weight_idx // 2
    col_idx = weight_idx % 2
    ax = axes[row_idx, col_idx]
    
    human_exp_cond2style = {
        'informative': {'edgecolor': goal_condition2color['informative'], 'facecolor':'w','hatch':'////' },
        'social': {'edgecolor': goal_condition2color['social'], 'facecolor':'w','hatch':'////' },
        'both': {'edgecolor': goal_condition2color['both'], 'facecolor':'w', 'hatch':'////'},
    }

    goal_condition2style = {        
        'none': {'edgecolor': 'gray', 'facecolor':'gray', 'alpha':0.12, 'ls':'dotted'},
        'informative': {'color': goal_condition2color['informative'], },
        'social': {'color': goal_condition2color['social'],},
        'both': {'color': goal_condition2color['both'],},
    }
    
    for_legend_goal_condition2style = {
        'none': {'edgecolor': 'gray', 'facecolor':'gray', 'alpha':0.12, 'ls':'dotted'},
        'informative': {'color': goal_condition2color['informative'], },
        'social': {'color': goal_condition2color['social'],},
        'both': {'color': goal_condition2color['both'],},
    }
    
    for j, human_exp_cond in enumerate(human_exp_conds):
        ax.bar(-1.2 + (j-1)*0.2, human_params[human_exp_cond][weight_name], width=0.16, **human_exp_cond2style[human_exp_cond])        
    
    for idx, api_model in enumerate(api_models):
        for j, goal_condition in enumerate(goal_conditions):
            df_api_subset = df_api[(df_api['llm_base'] == api_model) & (df_api['goal_condition'] == goal_condition)]
            ys = df_api_subset['{}_mean'.format(weight_name)].tolist()
            y = np.mean(ys)
            
            yerr = [[y - np.mean(df_api_subset['{}_hdi_2.5%'.format(weight_name)].tolist())], 
                    [np.mean(df_api_subset['{}_hdi_97.5%'.format(weight_name)].tolist()) - y]
                   ]
            
            if goal_condition == 'none':
                padding = 0.02
                ax.plot([idx+(0-1.5)*0.2-padding, idx+(3-1.5)*0.2+padding,], [y, y], ls='dotted', c='black', 
                        alpha=0.4)
                
                ax.fill_betweenx(
                    y=[np.mean(df_api_subset['{}_hdi_2.5%'.format(weight_name)].tolist()), np.mean(df_api_subset['{}_hdi_97.5%'.format(weight_name)].tolist())],
                    x1=idx+(0-1.5)*0.2-padding,
                    x2=idx+(3-1.5)*0.2+padding,
                    facecolor='gray',
                    edgecolor='none',
                    alpha=0.12,
                )

                continue

            ax.bar(idx+(j-2)*0.2, y, yerr=yerr, width=0.18, **goal_condition2style[goal_condition])
            
    ax.set_xticks([-1.2]+list(np.arange(3)))
    ax.set_xticklabels(['Human','Claude', 'Gemini', 'GPT'])

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if col_idx == 0:
        ax.set_ylabel('Posterior mean')
        
    ax.set_ylim(0, 1.01)
    ax.set_title(titles[weight_idx])

    if row_idx == 0 and col_idx == 0:
        human_patch = Patch(edgecolor='gray', facecolor='w', hatch='////', label='Human')
        llm_patch = Patch(color='silver', label='LLM')
        ax.legend(handles=[human_patch, llm_patch], bbox_to_anchor=(0.45, 1.35), loc='center', ncol=2, fontsize=10, title='Subject')


    if row_idx == 0 and col_idx == 1:
        patches = []
        for n, goal_condition in enumerate(goal_conditions):
            if goal_condition == 'none':
                patch = Patch(**for_legend_goal_condition2style[goal_condition],label=goal_condition.title())
                line_part = Line2D([0], [0], color='gray', marker='None', ls='dotted')
                combined_handle = (patch, line_part)
                patches.append(combined_handle)
            else:
                patches.append(Patch(**for_legend_goal_condition2style[goal_condition],
                     label=goal_condition.title()))
        ax.legend(handles=patches, bbox_to_anchor=(0.22, 1.35),  loc='center', ncol=4, fontsize=10, 
                  labels = [goal_condition.title() for goal_condition in goal_conditions],
                  title='Goal condition')

    ax.set_yticks([0, 0.25,0.50,0.75, 1.0])
    ax.set_yticklabels(['0.00', '0.25','0.50','0.75', '1.00'])

plt.subplots_adjust(wspace=0.1, hspace=0.32)
plt.savefig('fig/speaker2_weight_human_api_models_comparison_by_goal_condition.pdf', bbox_inches='tight')
plt.show()


# Line plot (reasoning budget)
api_models = ['anthropic', 'gemini', 'openai']
api_model_markers = ['^', 'x', 'D']
api_model_pretty_names = ['Claude', 'Gemini', 'GPT']
api_model2marker = dict(zip(api_models, api_model_markers))
api_model2pretty_name = dict(zip(api_models, api_model_pretty_names))

goal_conditions = ['none', 'informative', 'social', 'both']
goal_colors = ['k', '#0099CC', '#FF6666', '#997A8F']
goal_condition2color = dict(zip(goal_conditions, goal_colors))

titles = [
        'Information utility ' + r'$\omega_{inf}$', 
        'Social utility ' + r'$\omega_{soc}}$',
        'Presentational utility ' + r'$\omega_{pre}$',
        'Projected mixture '+r'$\phi$',
]

fig, axes = plt.subplots(1, 4, figsize=(11, 3.5), sharey=True)

for weight_idx, weight_name in enumerate(weight_names):
    row_idx = 0
    col_idx = weight_idx
    ax = axes[col_idx]
    for goal_condition_idx, goal_condition in enumerate(goal_conditions):
        goal_condition2style = {
            'none': {'color': goal_condition2color['none'], },
            'informative': {'color': goal_condition2color['informative'], },
            'social': {'color': goal_condition2color['social'],},
            'both': {'color': goal_condition2color['both'],},
        }

        for_legend_goal_condition2style = {
            'none': {'color': goal_condition2color['none'], },
            'informative': {'color': goal_condition2color['informative'], },
            'social': {'color': goal_condition2color['social'],},
            'both': {'color': goal_condition2color['both'],},
        }

        ys_averaged_over_models = []
        
        for idx, api_model in enumerate(api_models):
            y_all = []
            yerr = [[], []]
            for j, reasoning in enumerate(reasonings):
                df_api_subset = df_api[(df_api['llm_base'] == api_model) & (df_api['reasoning'] == reasoning) & (df_api['goal_condition'] == goal_condition)]
                ys = df_api_subset['{}_mean'.format(weight_name)].tolist()
                y = np.mean(ys)
                y_all.append(y)

                yerr[0].append(y - np.mean(df_api_subset['{}_hdi_2.5%'.format(weight_name)].tolist()))
                yerr[1].append(np.mean(df_api_subset['{}_hdi_97.5%'.format(weight_name)].tolist()) - y)

            ax.errorbar(np.arange(3), y_all, color=goal_condition2color[goal_condition], mfc='none', marker=api_model2marker[api_model],
                        alpha=0.26, linewidth=0.5, ms=4, ls='--')
            ys_averaged_over_models.append(y_all)
            
        ax.errorbar(np.arange(3), np.mean(ys_averaged_over_models, axis=0), color=goal_condition2color[goal_condition],
                    marker='none', linewidth=3, ms=8)
        
        ax.set_xticks(list(np.arange(3)))
        ax.set_xticklabels(['None', 'Low', 'Medium'])
        ax.set_xlim(-0.25, 2.25)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if weight_idx == 0:
            ax.set_ylabel('Posterior mean')

        ax.set_ylim(0, 1.01)
        ax.set_title(titles[weight_idx])

        if row_idx == 0 and col_idx == 0:
            patches = []
            for n, api_model in enumerate(api_models):
                patches.append(Line2D([0], [0], mec='gray', mfc='none', marker=api_model2marker[api_model], ls='none',
                     label=api_model2pretty_name[api_model]))
            ax.legend(handles=patches, bbox_to_anchor=(1, 1.2),  loc='center', ncol=3, fontsize=10, title='LLM')

        if row_idx == 0 and col_idx == 2:
            patches = [Patch(**for_legend_goal_condition2style[goal],
                         label=goal.title()) for goal in goal_conditions]
            ax.legend(handles=patches, bbox_to_anchor=(0.75, 1.2),  loc='center', ncol=4, fontsize=10, 
                      labels = [goal_condition.title() for goal_condition in goal_conditions],
                      title='Goal condition')

        ax.set_yticks([0, 0.25,0.50,0.75, 1.0])
        ax.set_yticklabels(['0.00', '0.25','0.50','0.75', '1.00'])
    
fig.supxlabel('Reasoning budget', y=-0.01)
plt.subplots_adjust(wspace=0.1, hspace=0.35)
plt.savefig('fig/speaker2_weight_api_models_comparison_by_reasoning_budget_with_goal_condition_1_by_4.pdf', bbox_inches='tight')
plt.show()

