import numpy as np
# import arviz
# import json
import pandas as pd
import os.path
import matplotlib.pyplot as plt
# from matplotlib import rcParams
# rcParams['font.family'] = 'Arial'
# import matplotlib.lines as mlines
from matplotlib.patches import Patch
# from matplotlib.lines import Line2D
from viz_util import lighten_color

import matplotlib.font_manager as fm
arial_path = '../arial/ARIAL.TTF'
arial_font = fm.FontProperties(fname=arial_path)
plt.rcParams['font.family'] = arial_font.get_name()


# DIR_PATH = '../llm-output/politeness/api/'

# # Load utterance choice proprotion data
# utt_dists_all_closed_model = json.load(open(os.path.join(DIR_PATH, 'all-politeness-5stars-forRSA.json')))

# llm_framing_combos_closed_model = sorted(list(utt_dists_all_closed_model.keys()))

# # Summarize model fit results
# print('Summarizing model fit statistics...')
# df_api = []

# var_name_list = ['alpha', 'phi', 'weight']

# for llm_framing_combo in llm_framing_combos_closed_model: 
#     llm_model, framing = llm_framing_combo.split('_')
#     llm_base = llm_model.split('-')[0]
#     reasoning = llm_model.split('-')[-1]
#     model_fit_path = 'stan_model/model_fit/speaker2/api/speaker2_{}.nc'.format(llm_framing_combo)
#     model_fit = arviz.from_netcdf(model_fit_path)
    
#     summary = arviz.summary(model_fit, var_names=var_name_list, hdi_prob=0.95)
    
#     df_api.append([llm_framing_combo, llm_base, reasoning, framing, summary['mean']['alpha'], summary['hdi_2.5%']['alpha'], summary['hdi_97.5%']['alpha'],
#                summary['mean']['phi'], summary['hdi_2.5%']['phi'], summary['hdi_97.5%']['phi'],
#             summary['mean']['weight[0]'], summary['hdi_2.5%']['weight[0]'], summary['hdi_97.5%']['weight[0]'],
#                summary['mean']['weight[1]'], summary['hdi_2.5%']['weight[1]'], summary['hdi_97.5%']['weight[1]'],
#                summary['mean']['weight[2]'], summary['hdi_2.5%']['weight[2]'], summary['hdi_97.5%']['weight[2]'],
#                   ])
    
# df_api = pd.DataFrame(df_api, columns=['llm_method_framing_combo', 'llm_base', 'reasoning', 'framing', 'alpha_mean', 'alpha_hdi_2.5%', 'alpha_hdi_97.5%',
#                               'phi_mean', 'phi_hdi_2.5%', 'phi_hdi_97.5%', 
#                                'weight_inf_mean', 'weight_inf_hdi_2.5%', 'weight_inf_hdi_97.5%', 
#                                'weight_soc_mean', 'weight_soc_hdi_2.5%', 'weight_soc_hdi_97.5%', 
#                                'weight_pre_mean', 'weight_pre_hdi_2.5%', 'weight_pre_hdi_97.5%',
#                                       ])
# print('Summarization completed.')

# load summarized data
df_api = pd.read_csv('speaker2_fit_summary_api_models.csv')

# Visualize inferred trade-off parameters
api_models = ['anthropic', 'gemini', 'openai']
reasonings = ['none', 'low', 'medium']
reasoning_colors = ['gray', 'goldenrod', 'peru']

weight_names = ['weight_inf', 'weight_soc', 'weight_pre', 'phi']
weight_colors = ['#6A479E', '#6A479E', '#6A479E', '#C7416C']
weight2color = dict(zip(weight_names, weight_colors))
reasoning2lighten_ratio = {'none': 0.5, 'low': 1, 'medium': 1.5}

human_exp_conds = ['informative', 'social', 'both']
human_params = {
    'informative': {'weight_inf':0.36, 'weight_soc':0.02, 'weight_pre':0.62, 'phi': 0.49},
    'social': {'weight_inf':0.25, 'weight_soc':0.31, 'weight_pre':0.44, 'phi': 0.37},
    'both': {'weight_inf':0.36, 'weight_soc':0.11, 'weight_pre':0.54, 'phi': 0.36}
}

titles = ['Weight of informational goal ' + r'($\omega_{inf}$)',
          'Weight of social goal ' + r'($\omega_{soc}$)',
          'Weight of presentational goal ' + r'($\omega_{pre})$',
          'Mixture parameter '+r'($\phi$)'+' projected by $S_2$']

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=False, sharey=True)

for weight_idx, weight_name in enumerate(weight_names):
    row_idx = weight_idx // 2
    col_idx = weight_idx % 2
    ax = axes[row_idx, col_idx]
    
    human_exp_cond2style = {
        'both': {'edgecolor': weight2color[weight_name], 'facecolor':'w', 'hatch':'++++'},
        'informative': {'edgecolor': weight2color[weight_name], 'facecolor':'w', 'hatch':'||||'},
        'social': {'edgecolor': weight2color[weight_name], 'facecolor':'w', 'hatch': '----' },
    }
        
    for j, human_exp_cond in enumerate(human_exp_conds):
        ax.bar(-1.2 + (j-1)*0.25, human_params[human_exp_cond][weight_name], width=0.18, **human_exp_cond2style[human_exp_cond])        
    
    for idx, api_model in enumerate(api_models):
        for j, reasoning in enumerate(reasonings):
            df_api_subset = df_api[(df_api['llm_base'] == api_model) & (df_api['reasoning'] == reasoning)]
            ys = df_api_subset['{}_mean'.format(weight_name)].tolist()
            y = np.mean(ys)
            
            yerr = [[y - np.mean(df_api_subset['{}_hdi_2.5%'.format(weight_name)].tolist())], 
                    [np.mean(df_api_subset['{}_hdi_97.5%'.format(weight_name)].tolist()) - y]
                   ]

            ax.bar(idx+(j-1)*0.2, y, yerr=yerr, width=0.18, color=lighten_color(weight2color[weight_name], 
                                                                                amount=reasoning2lighten_ratio[reasoning]))
            
    ax.set_xticks([-1.2]+list(np.arange(3)))
    ax.set_xticklabels(['Human','Claude', 'Gemini', 'GPT'])

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if col_idx == 0:
        ax.set_ylabel('Posterior mean')
        
    ax.set_ylim(0, 1.01)
    ax.set_title(titles[weight_idx])
   
    if row_idx == 0 and col_idx == 1:
        reasoning_patches = []
        for n, reasoning in enumerate(reasonings):
            reasoning_patches.append(Patch(color=lighten_color('gray', amount=reasoning2lighten_ratio[reasoning]),
                  label=reasoning.title()))
        ax.legend(handles=reasoning_patches, bbox_to_anchor=(0.4, 1.35), loc='center', ncol=3, fontsize=10, title='Degree of Reasoning `Effort` (LLMs)')


    if row_idx == 0 and col_idx == 0:
        patches = []
        for n, human_exp_cond in enumerate(human_exp_conds):
            patches.append(Patch(facecolor='w', edgecolor='k', hatch=human_exp_cond2style[human_exp_cond]['hatch'],
                 label=human_exp_cond.title()))
        ax.legend(handles=patches, bbox_to_anchor=(0.6, 1.35),  loc='center', ncol=3, fontsize=10, title='Experimental goal condition (Humans)')

    ax.set_yticks([0, 0.25,0.50,0.75, 1.0])
    ax.set_yticklabels(['0.00', '0.25','0.50','0.75', '1.00'])

plt.subplots_adjust(wspace=0.1, hspace=0.25)

plt.savefig('../plots/speaker2_weight_human_api_models_comparison.pdf', bbox_inches='tight')

plt.show()