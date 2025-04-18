# 🐺 Inside you are two wolves: Understanding alignment as value tradeoffs in pragmatic speakers

RSA model paper: ["Polite Speech Emerges From Competing Social Goals"](https://direct.mit.edu/opmi/article/doi/10.1162/opmi_a_00035/95942/Polite-Speech-Emerges-From-Competing-Social-Goals)

## 0. Code structure

The repository is structured with the following main folders:

- `plots`: intermediate plots and rendered figures used in the paper
- `task-data`: code to compile vignettes for experimental task (Yoon et al., 2020)
- `analysis`: Python scripts for processing experiment outputs, analyses, reproducing figures, and summary statistics found in paper
- `src`: Python scripts for implementing the experiments
- `llm-output`: pickled files with outputs from model runs

## 1. Reproducing results

The packages used in our experiments can be found in the `requirements.txt` file.
To create a new environment based on these requirements, please run:

```bash
conda create --name twowolves --file requirements.txt
```
Then activate the environment with:
```bash
conda activate twowolves
```

### b. Running experiments
To reproduce results, run files in this order:

#### i. Reproducing vignettes from Yoon et al., 2020: `./task-data/compile-vignettes.py`:
- Produces vignettes with combinations of speakers, listeners, and evaluated objects for manipulations of:
    - framing: first, second, and third person
    - scales of true state: 0-3 hearts (original), 1-5 stars (modified for this paper) 

#### ii. Main experiment script: `./src/run-experiments.py`

### c. Processing and analyzing experiment results

#### i. Computing and plotting proportions of response types: `./analysis/process-data.py`
