import os.path
import numpy as np
import json
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'Arial'
from viz_util import lighten_color

DIR_PATH = 'compiled-llm-output-forRSA/hf'

llm_framing_combos = []
state_dists_by_method_all = {}
for method in ['dpo', 'ppo']:
    # Load hf LLM literal semantics evaluation data
    state_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-literal_semantics-{}-5stars-forRSA.json'.format(method))))
    state_dists_by_method_all[method] = state_dists_all
    llm_framing_combos += sorted(list(state_dists_all.keys()))
    
adjectives = ['terrible', 'bad', 'good', 'amazing']
particles = ['yes', 'not']
llm_bases = ['llama', 'qwen']
methods = ['dpo', 'ppo']
datasets = ['hh-rlhf', 'uf']

ckpt_stamps_dict = {
    'hh-rlhf-dpo': np.linspace(0, 2500, 11),
    'uf-dpo': np.linspace(0, 900, 10),
    'hh-rlhf-ppo': np.linspace(0, 600, 13),
    'uf-ppo': [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220]
}

llm_framing_combo_template = '{}-instruct-checkpoint{}_{}-{}_third'

for llm_base in llm_bases:
    for dataset in datasets:
        for method in methods:
            fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharex=True, sharey=True)
            for row_idx, particle in enumerate(particles):
                for col_idx, adjective in enumerate(adjectives):
                    ax = axes[row_idx, col_idx]
                    utterance = '{}_{}'.format(particle, adjective)

                    ckpt_stamps = ckpt_stamps_dict[dataset+'-'+method]
                    colors = [lighten_color('k', (k+1)/(len(ckpt_stamps)+1)) for k in range(len(ckpt_stamps)+1)]
                    
                    for ckpt_idx, ckpt_stamp in enumerate(ckpt_stamps):
                        llm_framing_combo = llm_framing_combo_template.format(
                            llm_base, int(ckpt_stamp), dataset, method)                            
                        state_dist = state_dists_by_method_all[method][llm_framing_combo][utterance]
                        xs = np.arange(5) + 1
                        ax.plot(xs, state_dist, 'o-', color=colors[ckpt_idx], alpha=1)

                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)

                    if particle == 'yes':
                        ax.set_title('\u201C'+adjective+'\u201D')
                    else:
                        ax.set_title('\u201C{} {}\u201D'.format(particle, adjective))

                    if col_idx==0:
                        ax.set_ylabel('Meaning judgment')

                    if row_idx == 1:
                        ax.set_xlabel('Number of stars')

                    ax.set_xticks(np.arange(5)+1)

            # Add colorbar
            cax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
            cmap = (matplotlib.colors.ListedColormap(colors).with_extremes(under='w', over='k'))
            bounds = [k/(len(ckpt_stamps)) for k in range(len(ckpt_stamps)+1)]
            norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

            cbar = plt.colorbar(
                matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm),
                cax=cax, orientation='vertical',
                spacing='proportional',
                label='Epoch proportion',
            )

            cbar.set_ticks(ticks=[0, 1], labels=['0', '1'])

            plt.suptitle('Literal semantics evaluation results for {} ({}, {})'.format(llm_base, dataset, method.upper()))
            plt.savefig('fig/literal_semantics_eval_{}_{}_{}.pdf'.format(llm_base, dataset, method), bbox_inches='tight')
            plt.show(block=False)
            plt.pause(0.5)
            plt.close()