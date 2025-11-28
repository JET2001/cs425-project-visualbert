### VisualBERT Architectural Ablations for SIMMC 2.0

These architectural ablations are for the Multimodal Grounding Ambiguous Candidate Identification task, SIMMC 2.0 Subtask 1

---

### Run Analysis scripts
I use Python 3.12.5 for my experiments.

#### Run analysis scripts only
To run analysis scripts, you need LaTeX installed on your system.
```
pip install --no-cache-dir --default-timeout=100 -r requirements_analysis.txt
```

#### Parse a log file --> excel 
To parse a log file, change these to the relevant paths:
```
# analysis.py

LOG_PATH = "./final_logs/phaseA6-attn-supervision1762719270422.0.log"
OUT_PATH = "./processed/supervised-attn.xlsx"
```
Then run
```
python analysis.py
```

#### Visualize an excel file --> Matplotlib Figure
To generate all plots for VB ablations, you can just run:
```python
python visualize/plot_f1.py
``` 
This will generate plots from all experiments. 

### Run model development code
To run model development code, please install all needed dependencies using `requirements.txt`.

```
pip install --no-cache-dir --default-timeout=100 -r requirements.txt
```

#### Download SIMMC2.0 Dataset
Please follow the steps found in this README: https://github.com/facebookresearch/simmc2 

#### Run the baseline
To run the baseline, execute from the top level of this repository:
```python
python visualbert_gpt/training/run_baseline.py
```

#### Run Cross Attention modification
To run the cross attention modification, execute from the top level of this repository:
```
python visualbert_gpt/training/run_cross_attn.py
```

#### Run Supervised Attention Modification
To run the supervised attention modification, execute from the top level of this repository
```
python visualbert_gpt/training/run_supervised_attn.py
```

### Run Qwen2-VL
This is a Python Notebook - that has been run on the school's GPU. We have saved the outputs of the run in `qwen2-vl/baseline_sft_new.ipynb`. 
