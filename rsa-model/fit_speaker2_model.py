import numpy as np
from cmdstanpy import CmdStanModel
import arviz
import json
import pickle
import pandas as pd
import os.path
import time
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("-t", "--type", help="LLM type", type=str)
parser.add_argument("-m", "--method", help="Alignment method", type=str)
args = parser.parse_args()


def normalize(scores):
    total = np.sum(scores)
    return list(np.array(scores)/total)

np.random.seed(17)


# # For open models DPO
# llm_class = 'hf'
# DIR_PATH = 'compiled-llm-output-forRSA/{}'.format(llm_class)

# # Load literal semantics task data
# thetas_all = json.load(open(os.path.join(DIR_PATH, 'all-literal_semantics-dpo-5stars-forRSA.json')))

# # Load utterance choice proprotion data
# utt_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-politeness-dpo-5stars-forRSA.json')))


# # For closed models
# llm_class = 'api'

# DIR_PATH = 'compiled-llm-output-forRSA/{}'.format(llm_class)

# # Load literal semantics task data
# thetas_all = json.load(open(os.path.join(DIR_PATH, 'all-literal_semantics-5stars-forRSA.json')))

# # Load utterance choice proprotion data
# utt_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-politeness-5stars-forRSA.json')))


# ## For open models PPO
# llm_class = 'hf'
# DIR_PATH = 'compiled-llm-output-forRSA/{}'.format(llm_class)

# # Load literal semantics task data
# thetas_all = json.load(open(os.path.join(DIR_PATH, 'all-literal_semantics-ppo-5stars-forRSA.json')))

# # Load utterance choice proprotion data
# utt_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-politeness-ppo-5stars-forRSA.json')))



llm_class = args.type

if llm_class == 'hf':
    ## For open models
    DIR_PATH = 'compiled-llm-output-forRSA/{}'.format(llm_class)

    assert ((args.method == 'dpo') or (args.method == 'ppo'))
    alignment_method = args.method

    # Load literal semantics task data
    thetas_all = json.load(open(os.path.join(DIR_PATH, 'all-literal_semantics-{}-5stars-forRSA.json'.format(alignment_method))))

    # Load utterance choice proprotion data
    utt_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-politeness-{}-5stars-forRSA.json'.format(alignment_method))))
elif llm_class == 'api':
    DIR_PATH = 'compiled-llm-output-forRSA/{}'.format(llm_class)

    # Load literal semantics task data
    thetas_all = json.load(open(os.path.join(DIR_PATH, 'all-literal_semantics-5stars-forRSA.json')))

    # Load utterance choice proprotion data
    utt_dists_all = json.load(open(os.path.join(DIR_PATH, 'all-politeness-5stars-forRSA.json')))   
else:
    raise NotImplementedError()


utterances = ['yes_terrible', 'yes_bad', 'yes_good', 'yes_amazing', 'not_terrible', 'not_bad', 'not_good', 'not_amazing']
states = ['1', '2', '3', '4', '5']
n_state = len(states)

M = 130 # total count

llm_framing_combos = sorted(list(utt_dists_all.keys()))

model_type = 'speaker2'
model_path = 'stan_model/{}.stan'.format(model_type)

sm = CmdStanModel(stan_file=model_path)

for llm_framing_combo in llm_framing_combos: 

    print(llm_framing_combo)

    tokens = llm_framing_combo.split('_')
    literal_semantics_combo = '_'.join(tokens[:-1] + ['third'])

    thetas_dict = thetas_all[literal_semantics_combo]
    thetas = [[thetas_dict[utterance][state] for state in range(n_state)] for utterance in utterances]

    utt_dists_dict = utt_dists_all[llm_framing_combo]
    utt_dists = [[utt_dists_dict[state][utterance] for utterance in utterances] for state in states]
    u_freq = [[np.round(utt_dists_dict[state][utterance]*M) for utterance in utterances] for state in states]

    P_L0 = [normalize([thetas_dict[utterance][state] for state in range(n_state)]) for utterance in utterances]

    V_L0 = [np.sum([(state+1)*P_L0[k][state] for state in range(n_state)]) for k in range(len(utterances))]

    data = {
      "N": len(states), # Number of states
      "K": len(utterances), # Number of utterances
      "u_freq": np.array(u_freq, dtype='int').tolist(),
      "P_L0": np.array(P_L0).tolist(),
      "V_L0": np.array(V_L0).tolist(),
      "J": 3,
      "M": 11,
      "possible_phi": np.linspace(0, 1, 11),
      "state_value": np.array(np.arange(n_state)+1, dtype='float')
    }

    seed = int(np.round(np.random.random()*10000))
    fit = sm.sample(data=data, chains=4, iter_warmup=2000, iter_sampling=2000, show_progress=False, show_console=False, seed=seed, adapt_delta=0.9)

    # fit.save_csvfiles(dir="stan_model/mcmc_output")

    start_time = time.time()
    model_fit = arviz.from_cmdstanpy(fit)
    print((time.time() - start_time), 's')

    savepath = 'stan_model/model_fit/speaker2/{llm_class}/{model_type}_{llm_framing_combo}.nc'.format(llm_class=llm_class, model_type=model_type, llm_framing_combo=llm_framing_combo)
    arviz.to_netcdf(model_fit, savepath)
