import os.path
import numpy as np
import json
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'Arial'
from matplotlib.patches import Patch

DIR_PATH = 'compiled-llm-output-forRSA/hf'

llm_framing_combos = []
utt_dists_by_method_all = {}

for method in ['dpo', 'ppo']:
    # Load utterance choice proprotion data
    utt_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-politeness-{}-5stars-forRSA.json'.format(method))))
    utt_dists_by_method_all[method] = utt_dists_all
    llm_framing_combos += sorted(list(utt_dists_all.keys()))
    
var_name_list = ['alpha', 'phi', 'weight']
states = ['1', '2', '3', '4', '5']
framings = ['first', 'second', 'third']
llm_bases = ['llama', 'qwen']
methods = ['dpo', 'ppo']
datasets = ['hh-rlhf', 'uf']
llm2color = {'llama':'cornflowerblue', 'qwen':'salmon'}
method2ls = {'hh-rlhf-dpo':'-', 'uf-dpo':'--'}
utterances = ['yes_terrible', 'yes_bad', 'yes_good', 'yes_amazing', 'not_terrible', 'not_bad', 'not_good', 'not_amazing']
utt_colors = ['rebeccapurple', 'magenta', 'orange', 'gold', 'rebeccapurple', 'magenta', 'orange', 'gold']
hatches = [None, None, None, None, '//', '//', '//', '//']
utt2color=dict(zip(utterances, utt_colors))
utt2hatch=dict(zip(utterances, hatches))

ckpt_stamps_dict = {
    'hh-rlhf-dpo': np.linspace(0, 2500, 11),
    'uf-dpo': np.linspace(0, 900, 10),
    'hh-rlhf-ppo': np.linspace(0, 600, 13),
    'uf-ppo': [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220]
}

for method in methods:
    utt_dists_all = utt_dists_by_method_all[method]
    for state in states:
        fig, axes = plt.subplots(4, 3, figsize=(12, 15), sharey=True, sharex=True)
        for dataset_idx, dataset in enumerate(datasets):
            ckpt_stamps = ckpt_stamps_dict[dataset+'-'+method]

            for llm_idx, llm_base in enumerate(llm_bases):

                for frame_idx, framing in enumerate(framings):

                    row_idx = dataset_idx*2 + llm_idx
                    ax = axes[row_idx, frame_idx]

                    llm_framing_combo_template = '{}-instruct-checkpoint{}_{}-{}_{}'

                    ys = []
                    yerrs = [[], []]

                    for ckpt_stamp in ckpt_stamps:
                        llm_framing_combo = llm_framing_combo_template.format(llm_base, int(ckpt_stamp), dataset, method, framing)

                        u_dist = utt_dists_all[llm_framing_combo][state]

                        bottom = 0

                        for utterance in utterances:
                            ax.bar(ckpt_stamp/ckpt_stamps[-1], u_dist[utterance], width=0.9*(1/len(ckpt_stamps)), 
                                   color=utt2color[utterance], bottom=bottom, hatch=utt2hatch[utterance])
                            bottom += u_dist[utterance]

                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)

                    ax.set_title('{} ({},{}), {} person'.format(llm_base.title(), dataset, method, framing.title()))

                    if row_idx == 0 and frame_idx == 2:
                        u_patches = []
                        for n, utterance in enumerate(utterances[::-1]):
                            u_patches.append(Patch(facecolor=utt2color[utterance], edgecolor='k',
                                                   hatch=utt2hatch[utterance],
                                 label=utterance))
                        ax.legend(handles=u_patches, bbox_to_anchor=(0.95, 1.2), loc='lower right', ncol=1, fontsize=11)

                    if row_idx == 3:
                        ax.set_xlabel('Epoch')

                    if frame_idx == 0:
                        ax.set_ylabel('Proportion')


        plt.suptitle('Distribution of LLMs’ responses on polite speech task\n(State$=${} star, method$=${})'.format(state, method.upper()), fontsize=15)

        plt.subplots_adjust(wspace=0.1, hspace=0.25)

        plt.savefig('fig/llm_u_dist_state={}_method={}.pdf'.format(state, method), bbox_inches='tight')
        plt.show(block=False)
        plt.pause(0.5)
        plt.close()