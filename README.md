# Learning Hidden Electricity Consumption Patterns Using the Baum–Welch Algorithm

## Course Information
- **Course:** Stochastic Processes
- **Semester:** Fall 2026
- **Academic Year:** 2026–2027

## Project Overview

This project aims to learn the parameters of a Hidden Markov Model (HMM) from electricity consumption observation sequences using the Baum–Welch algorithm.

The model will identify underlying electricity consumption patterns based on observed consumption data, without using predefined hidden-state labels during training.

Continuous electricity consumption measurements will be converted into a finite set of observation symbols: Low, Medium, and High.

The Baum–Welch algorithm will estimate the model parameters, including the initial state distribution, transition matrix, and emission matrix.

## Project Objectives

- Obtain and preprocess real electricity consumption data.
- Convert continuous measurements into discrete observation symbols.
- Define an appropriate Hidden Markov Model structure.
- Implement the Forward and Backward algorithms.
- Calculate Gamma (γ) and Xi (ξ).
- Implement the Baum–Welch parameter estimation algorithm from scratch.
- Analyze model convergence using log-likelihood.
- Compare results obtained from different initializations.
- Evaluate the trained model using Viterbi decoding or sequence likelihood.

## Dataset Description

The project will use electricity consumption measurements containing sequential observations over time.

**Dataset preparation:**
- Select an appropriate subset of the electricity consumption dataset.
- Handle missing and invalid values.
- Extract relevant electricity consumption measurements.
- Convert continuous measurements into three discrete observation symbols.

| Observation Symbol | Description |
|---|---|
| Low | Low electricity consumption |
| Medium | Moderate electricity consumption |
| High | High electricity consumption |

The dataset source, selected features, subset size, and preprocessing decisions will be documented in the final report.

## Hidden Markov Model Design

The model will contain hidden states representing underlying electricity consumption patterns.

The initial model will use three hidden states. Their meanings will be interpreted after training based on their learned emission probabilities.

The HMM parameters are:

- **P:** State transition probability matrix.
- **E:** Observation emission probability matrix.
- **π:** Initial hidden-state distribution.

The parameters will be estimated using observation sequences without providing hidden-state labels during training.

## HMM Parameter Learning and Analysis

The project will cover the following mathematical requirements:

### R1 – Dataset
Obtain a real or public dataset containing observation sequences. Describe its source, size, preprocessing, and conversion into finite observation symbols.

### R2 – Model Design
Choose the number of hidden states, justify the selection, and explain what each hidden state is expected to represent.

### R3 – Initialization
Define and initialize the initial state distribution (π), transition matrix (P), and emission matrix (E). Ensure that every probability distribution sums to 1.

### R4 – Baum–Welch Algorithm
Implement the algorithm from scratch, including:

- Forward algorithm.
- Backward algorithm.
- Gamma (γ) calculations.
- Xi (ξ) calculations.
- Re-estimation of P, E, and π.

Ready-made HMM libraries may be used only to compare results, not as a replacement for the implementation.

### R5 – Convergence
Iterate the Baum–Welch algorithm until convergence. Define the stopping criterion and plot log-likelihood against the iteration number.

### R6 – Results
Present the final learned P, E, and π matrices and interpret the discovered hidden states.

### R7 – Different Initializations
Run the algorithm using at least two different initializations, compare the resulting parameters and log-likelihoods, and explain any differences.

### R8 – Using the Learned Model
Use the trained HMM to decode at least one observation sequence using Viterbi or calculate the likelihood of a new observation sequence.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook

## Repository Structure

```text
stochastic-processes-electricity-hmm/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── preprocessing.py
│   ├── hmm_model.py
│   ├── forward.py
│   ├── backward.py
│   ├── gamma_xi.py
│   ├── baum_welch.py
│   └── viterbi.py
│
├── notebooks/
├── tests/
├── docs/
│   └── report/
│
├── requirements.txt
├── .gitignore
└── README.md
```


## Project Status
In Progress
