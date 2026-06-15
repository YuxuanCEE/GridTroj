<p align="center">
  <img src="intro.png" width="80%" />
</p>
<h1 align="center">Mind the Intention: Task-Aware Backdoor Attacks for Forecast-Driven Distribution Network Operations</h1>
<h3 align="center">🎉 TSG 2026 🎉</h3>

---



## 🔧 Basic Information
We propose **GridTroj**, a unified backdoor framework for
forecast-based distribution network operation. By centering the attack design on
the attacker’s operational intention, GridTroj can effectively translate malicious
forecasting targets into downstream operational disruptions.

## 📐 The Overall Framework
![The overall framework of GridRAG](GridTroj_framework.png)

Its architecture is built upon two key innovations: 
1) **Intention Planner** selects target timing, variables, patterns, and poison
samples according to the physical characteristics of downstream tasks. 
2) **Backdoor Realizer** implements a pluggable DER time series backdoor
architecture that is compatible with various mainstream forecasting models.

## 📁 Project Structure

```
GridTroj/
│───README.md                             # Project documentation
│───requirements.txt                      # Python dependencies
│───attack.py                             # Backdoor attack logic
│───dataset.py                            # Data loading and preprocessing
│───run.py                                # Main training entry point
│───timefeatures.py                       # Datetime feature encoding
│───trainer.py                            # Training loop
│───trigger.py                            # GCN-based trigger generator
│───trigger_locator.py                    # Attention-based trigger segment locator
│───configs/ 
│   │───default_config.yaml               # Model and dataset configurations
│   └───train_config.yaml                 # Training / attack hyperparameters
│───data/                                 # Dataset directory
│   │───evaluation/                       # DER evaluation CSVs by scenario
│   │───ieeexx_type_xx.csv                # Raw DER time series data
│   └───...
│───forecast_models/                      # Forecasting backbones
│   │───layers/                           # Shared Transformer component
│   │───Autoformer.py                     # Autoformer
│   └───...
│───downstream/
│   │───data/                             # Network topology and load profiles
│   │───models/                           # SOCP optimization models
│   │───solvers/                          # Optimization solver interface
│   │───utils/                            # Constraint violation utilities
│   │───run_full_stage.py                 # End-to-end downstream evaluation
│   └───config_networks.py                # IEEE network topology configs
└───...
```

## 🚀 Quick Start
### 1. Backdoor Training
We provide a complete pipeline for backdoor training. 
Simply run `run.py`.
We offer flexible parameter configurations: use the `--model_name` parameter to select
different forecasting backbone and the `--trigger_locator` related parameters to specify the multi-trigger strategy.

Download the following datasets from https://www.jianguoyun.com/p/DTA1DOsQgv7ODRid4KYGIAA and place them in the `data/` directory:
- `ieee33_pv_18.csv`
- `evaluation`

> **Note**:  
> - You can customize your own dataset, as long as the format remains consistent.
> - This is only a demo for running the pipeline, not the complete experimental data in this study. 

The ckpt will be saved in the `checkpoints/` directory as `.pth` files.

### 2. Downstream Evaluation
We have implemented three types of downstream tasks: Task A: **Volt-Var Control**, which minimizes power loss
and voltage violation penalties. Task B: **Economic Dispatch**, which minimizes the total operating cost
with energy storage, time-of-use prices and tie-line power exchange. Task C: **Active/Reactive Coordinated
Optimization**, the most complex task, includes all devices in Tasks A and B and further incorporates
flexible EV scheduling. Its objective is to minimize the total operating cost while considering voltage
security and EV user satisfaction.

You can switch `TASK_NAME` to select different tasks and run `run_full_stage.py`.

> **Note**:  
> - Make sure you have run `run.py` beforehand;
otherwise, the downstream evaluation module will fail to execute.
> - This repository contains code for review purposes. The complete implementation will be released upon paper acceptance. 

## 📊 Experiment Results
![Main results](main_results.png)

We evaluate GridTroj on three representative distribution network operation tasks and compare it
with compatible attack baselines. GridTroj achieves SOTA attack performance, inducing the strongest
**operational disruption** while maintaining high **stealthiness**.

---

<p align="center">✨ Thank you for exploring GridTroj. Together, let's build a robust future! ✨</p>