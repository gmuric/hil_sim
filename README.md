```markdown
# Human-in-the-Loop Simulation Framework

A lightweight framework for running **Monte Carlo simulations** of human-in-the-loop classification systems with dual-threshold decision boundaries.  
All computation and plotting are contained in `hil_sim.py`, while the Jupyter notebook only orchestrates and visualizes results.

---

## 📦 Repository Structure

```

.
├── hil_sim.py                 # Core simulation and plotting library
├── run_simulations.ipynb      # Example notebook that runs experiments
├── figures/                   # Output figures (auto-created)
├── requirements.txt           # Dependencies
└── README.md

````

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
````

Dependencies include:

* numpy
* pandas
* matplotlib
* scipy
* tqdm

To open the notebook:

```bash
jupyter lab
# or
jupyter notebook
```

---

## 🚀 Running Simulations

Open **`run_simulations.ipynb`** and execute all cells.
The notebook will:

1. Import the library
2. Configure simulation parameters
3. Run threshold sweeps
4. Generate and save publication-ready plots to `figures/`

Example:

```python
import hil_sim as hs

cfg = hs.SimConfig()
cfg.N = 1000
cfg.mc_trials = 100
cfg.mode = "beta_mixture"

res_mix = hs.sweep_thresholds(cfg)
```

---

## 📈 Generating Plots

Example (save figure automatically):

```python
frontier = hs.plot_workload_vs_accuracy_pub(
    res_mix['sweep_df'],
    metric="f1_overall",
    y_label="F1 Overall",
    N=cfg.N,
    save_path="figures/workload_vs_f1.pdf"
)
```

All plotting functions automatically create the output folder if it does not exist.


## 🧪 Using Empirical Data

To use your own probability data instead of synthetic ones:

```python
cfg = hs.SimConfig()
cfg.mode = "empirical"
cfg.empirical_source = "../data/your_probability_distribution.csv"
cfg.empirical_column = "Probability"
cfg.empirical_sample = 2000

res_empirical = hs.sweep_thresholds(cfg)
```

Make sure your CSV file contains a numeric column with probabilities between 0 and 1.

---

## 🧩 Reproducibility

* Control randomness with `cfg.rng_seed`
* Increase `mc_trials` for more accurate averages
* Adjust `t_low_grid` and `t_high_grid` for finer threshold resolution

---

## 📜 License

MIT License © 2025
Free to use, modify, and distribute with attribution.

```
```
