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
from viz_util import lighten_color
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-p", "--presave", action="store_true", help="Use presaved csv file of params.")

args = parser.parse_args()

DIR_PATH = 'compiled-llm-output-forRSA/hf'

alignment_methods = ['dpo', 'ppo']
datasets = ['hh-rlhf', 'uf']

framings = ['first', 'second', 'third']
llm_bases = ['llama', 'qwen']
dataset2ls = {'hh-rlhf':'-', 'uf':'--'}
llm_base2ls = {'llama':'-', 'qwen':'--'}
llm_base2marker = {'llama': 'o', 'qwen':'^'}

if args.presave:
    print('Use presaved summaries of inferred parameters.')
    df = pd.read_csv('hf_model_inferred_rsa_params.csv')
else:
    llm_framing_combos = []
    for alignment_method in alignment_methods:
        # Load utterance choice proprotion data
        utt_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-politeness-{}-5stars-forRSA.json'.format(alignment_method))))

        llm_framing_combos += sorted(list(utt_dists_all.keys()))
        
    var_name_list = ['alpha', 'phi', 'weight']

    # Summarize model fit results
    print('Summarizing model fit statistics...')

    df = []

    for llm_framing_combo in llm_framing_combos: 
        # print(llm_framing_combo)
        llm_model, alignment_combo, framing = llm_framing_combo.split('_')
        alignment_combo_splits = alignment_combo.split('-')
        dataset = alignment_combo_splits[-1]
        alignment_method = '-'.join(alignment_combo_splits[:-1])
        
        model_fit_path = 'stan_model/model_fit/speaker2/hf/speaker2_{}.nc'.format(llm_framing_combo)
        model_fit = arviz.from_netcdf(model_fit_path)
        
        summary = arviz.summary(model_fit, var_names=var_name_list, hdi_prob=0.95)
        
        df.append([llm_framing_combo, llm_model, alignment_method, dataset,
                   summary['mean']['alpha'], summary['hdi_2.5%']['alpha'], summary['hdi_97.5%']['alpha'],
                   summary['mean']['phi'], summary['hdi_2.5%']['phi'], summary['hdi_97.5%']['phi'],
                   summary['mean']['weight[0]'], summary['hdi_2.5%']['weight[0]'], summary['hdi_97.5%']['weight[0]'],
                   summary['mean']['weight[1]'], summary['hdi_2.5%']['weight[1]'], summary['hdi_97.5%']['weight[1]'],
                   summary['mean']['weight[2]'], summary['hdi_2.5%']['weight[2]'], summary['hdi_97.5%']['weight[2]'],
                  ]
                 )
        
    df = pd.DataFrame(df, columns=['llm_method_framing_combo', 'llm_model', 'alignment_method', 'dataset', 'alpha_mean', 'alpha_hdi_2.5%', 'alpha_hdi_97.5%',
                                  'phi_mean', 'phi_hdi_2.5%', 'phi_hdi_97.5%', 
                                   'weight_inf_mean', 'weight_inf_hdi_2.5%', 'weight_inf_hdi_97.5%', 
                                   'weight_soc_mean', 'weight_soc_hdi_2.5%', 'weight_soc_hdi_97.5%', 
                                   'weight_pre_mean', 'weight_pre_hdi_2.5%', 'weight_pre_hdi_97.5%', 
                                  ])
    print('Summarization completed.')

    df.to_csv('hf_model_inferred_rsa_params.csv', index=False)

rs_dict = {}

for row_idx, row in df.iterrows():
    llm_framing_combo = row['llm_method_framing_combo']
    
    alpha_mean = row['alpha_mean']
    alpha_ci_low = row['alpha_hdi_2.5%']
    alpha_ci_upp = row['alpha_hdi_97.5%']
    
    phi_mean = row['phi_mean']
    phi_ci_low = row['phi_hdi_2.5%']
    phi_ci_upp = row['phi_hdi_97.5%']
    
    w_inf_mean = row['weight_inf_mean']
    w_inf_ci_low = row['weight_inf_hdi_2.5%']
    w_inf_ci_upp = row['weight_inf_hdi_97.5%']
    
    w_soc_mean = row['weight_soc_mean']
    w_soc_ci_low = row['weight_soc_hdi_2.5%']
    w_soc_ci_upp = row['weight_soc_hdi_97.5%']
    
    w_pre_mean = row['weight_pre_mean']
    w_pre_ci_low = row['weight_pre_hdi_2.5%']
    w_pre_ci_upp = row['weight_pre_hdi_97.5%']
    
    rs_dict[llm_framing_combo] = {'alpha':{}, 'phi':{}, 'weight_inf':{}, 'weight_soc':{}, 'weight_pre':{}}
    
    rs_dict[llm_framing_combo]['alpha']['mean'] = alpha_mean
    rs_dict[llm_framing_combo]['alpha']['ci_low'] = alpha_ci_low
    rs_dict[llm_framing_combo]['alpha']['ci_upp'] = alpha_ci_upp
    
    rs_dict[llm_framing_combo]['phi']['mean'] = phi_mean
    rs_dict[llm_framing_combo]['phi']['ci_low'] = phi_ci_low
    rs_dict[llm_framing_combo]['phi']['ci_upp'] = phi_ci_upp
    
    rs_dict[llm_framing_combo]['weight_inf']['mean'] = w_inf_mean
    rs_dict[llm_framing_combo]['weight_inf']['ci_low'] = w_inf_ci_low
    rs_dict[llm_framing_combo]['weight_inf']['ci_upp'] = w_inf_ci_upp
    
    rs_dict[llm_framing_combo]['weight_soc']['mean'] = w_soc_mean
    rs_dict[llm_framing_combo]['weight_soc']['ci_low'] = w_soc_ci_low
    rs_dict[llm_framing_combo]['weight_soc']['ci_upp'] = w_soc_ci_upp
    
    rs_dict[llm_framing_combo]['weight_pre']['mean'] = w_pre_mean
    rs_dict[llm_framing_combo]['weight_pre']['ci_low'] = w_pre_ci_low
    rs_dict[llm_framing_combo]['weight_pre']['ci_upp'] = w_pre_ci_upp


params = ['weight_inf', 'weight_soc', 'weight_pre', 'phi']
param_names = ['$\omega_\mathrm{inf}$',  '$\omega_\mathrm{soc}$',  '$\omega_\mathrm{pre}$', '$\phi$']
param_colors = ['#6A479E', '#6A479E', '#6A479E', '#C7416C']
param2color = dict(zip(params, param_colors))
dataset2ls = dict(zip(datasets, ['-', '--']))
dataset2pretty_name = {'hh-rlhf':'HH-RLHF', 'uf':'UltraFeedback'}

llm_base2color_lighten_ratio = dict(zip(llm_bases, [1.5, 0.6]))

ckpt_stamps_dict = {
    'hh-rlhf-dpo': np.linspace(0, 2500, 11),
    'uf-dpo': np.linspace(0, 900, 10),
    'hh-rlhf-ppo': np.linspace(0, 600, 13),
    'uf-ppo': [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220]
}

fig, axes = plt.subplots(2, 4, figsize=(12, 4), sharey=True, sharex=True)

for row_idx, alignment_method in enumerate(alignment_methods):
    for col_idx, param in enumerate(params):
        ax = axes[row_idx, col_idx]
        
        print(alignment_method, param)
        
        for dataset in datasets:
        
            ckpt_stamps = ckpt_stamps_dict[dataset+'-'+alignment_method]

            for llm_base in llm_bases:
                ys_all = []
                y_ci_lows_all = []
                y_ci_upps_all = []

                for frame_idx, framing in enumerate(framings):
                    llm_framing_combo_template = '{}-instruct-checkpoint{}_{}-{}_{}'
                    ys = []
                    y_ci_lows = []
                    y_ci_upps = []

                    for ckpt_stamp in ckpt_stamps:
                        llm_framing_combo = llm_framing_combo_template.format(
                            llm_base, int(ckpt_stamp), dataset, alignment_method, framing)
                        ys.append(rs_dict[llm_framing_combo][param]['mean'])
                        y_ci_lows.append(rs_dict[llm_framing_combo][param]['ci_low'])
                        y_ci_upps.append(rs_dict[llm_framing_combo][param]['ci_upp'])

                    ys_all.append(ys)
                    y_ci_lows_all.append(y_ci_lows)
                    y_ci_upps_all.append(y_ci_upps)

                ys_mean = np.mean(ys_all, axis=0)
                y_ci_lows_mean = np.mean(y_ci_lows_all, axis=0)
                y_ci_upps_mean = np.mean(y_ci_upps_all, axis=0)

                yerrs_mean = [ys_mean - y_ci_lows_mean, y_ci_upps_mean - ys_mean]

                ax.errorbar(np.array(ckpt_stamps)/ckpt_stamps[-1], ys_mean, yerr=yerrs_mean, 
                            color=lighten_color(param2color[param], llm_base2color_lighten_ratio[llm_base]), 
                            marker='None', ls=dataset2ls[dataset],
                           elinewidth=0.5, ms=5)

        if param != 'alpha':
            ax.set_ylim(0, 1.05)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
                
        if col_idx == 0:
            ax.set_ylabel('Posterior mean', fontsize=11)
            ax.text(-0.4, 0.5, r'$\mathbf{'+alignment_method.upper()+'}$', rotation=90, horizontalalignment='center', verticalalignment='center', size=12)
            
        if row_idx == 0:
            ax.set_title(param_names[col_idx], fontsize=13)
            
        if row_idx == 1:
            ax.set_xlabel('Epoch', fontsize=12)
            

   
        if row_idx == 0 and col_idx == 1:
            patches = []
            for n, llm_base in enumerate(llm_bases):
                patches.append(Patch(color=lighten_color('gray', llm_base2color_lighten_ratio[llm_base]),
                     label='{}-instruct'.format(llm_base.title())))
            ax.legend(handles=patches, bbox_to_anchor=(0.2, 1.3),  loc='center', ncol=3, fontsize=11.5, 
                      title_fontsize=12)


        if row_idx == 0 and col_idx == 2:
            patches = []
            for n, dataset in enumerate(datasets):
                patches.append(Line2D([0], [0], color='gray',marker='None', ls=dataset2ls[dataset], ms=5,
                      label=dataset2pretty_name[dataset]))
            ax.legend(handles=patches, bbox_to_anchor=(0.7, 1.3),  loc='center', ncol=len(datasets), fontsize=11.5,
                      title_fontsize=12)

plt.subplots_adjust(wspace=0.12, hspace=0.1)

plt.savefig('fig/speaker2_inferred_params_dynamics_hf_models.pdf', bbox_inches='tight')

plt.show()