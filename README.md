# Multi-Stage Materials Discovery Framework

**ML-driven discovery of substrate–coating systems for PEM fuel-cell bipolar plates.**

A four-stage materials-informatics pipeline that goes from ~3,000 candidate substrates in the
[Materials Project](https://next-gen.materialsproject.org/) DFT database to **8 composite systems
that pass all eight U.S. Department of Energy (DOE) bipolar-plate targets**, combining
physics-informed features, ensemble ML, multi-objective Pareto optimisation and hard-constraint
validation.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=flat)
![pymatgen](https://img.shields.io/badge/pymatgen-matminer-4B8BBE?style=flat)

---

## Why

Bipolar plates make up a large share of a PEM fuel-cell stack's weight and cost. Metallic plates are
cheap and thin but corrode in the acidic cell environment, so they need a protective coating — and
the substrate and coating have to agree thermally and mechanically or the interface fails. The
search space (substrates × coatings) is far too large to test experimentally, so this project
narrows it computationally.

## Pipeline

```
 Materials Project (~3,000 substrates)
        │
 Stage 1 ─ Substrate screening
        │   physics-informed features (pymatgen / matminer)
        │   7-component weighted score + ensemble models (Random Forest, XGBoost gradient boosting, logistic regression)
        ▼
 Stage 2 ─ Substrate–coating pairing (~960 pairs)
        │   thermal-expansion & elastic mismatch features
        │   hybrid ML + penalty model for interfacial failure / corrosion risk
        ▼
 Stage 3 ─ Multi-objective Pareto optimisation
        │   ε-dominance over 6 objectives: durability, electrical, thermal,
        │   mechanical, weight, cost
        ▼
 Stage 4 ─ DOE constraint validation
            8 hard targets (conductivity, thermal, strength, stability,
            corrosion, H₂ permeation, weight, cost)  →  8 compliant systems
```

## Results

| Stage | In | Out |
|------|----|-----|
| 1 · Substrate screening | ~3,000 Materials Project entries | top-ranked substrates |
| 2 · Pairing | ~960 substrate–coating pairs | ranked by interfacial-risk-adjusted score |
| 3 · Pareto optimisation | ranked pairs | Pareto front across 6 objectives |
| 4 · DOE validation | Pareto front | **8 fully DOE-compliant systems** |

The compliant systems are all protected by **DLC** or **Au** coatings (e.g. Mo₃P/DLC, CrAs₂/Au,
MoAs₂/Au), consistent with the corrosion- and hydrogen-barrier requirements. Full per-constraint
results are in [`outputs_stage4/doe_validation_results.csv`](outputs_stage4/doe_validation_results.csv).

| Pareto front: cost vs durability | DOE constraint pass counts |
|---|---|
| ![](outputs_stage3/pareto_cost_vs_durability.png) | ![](outputs_stage4/doe_constraint_pass_counts.png) |

The full method, ablation study and ranking-stability analysis are written up in
[`research_report.tex`](research_report.tex).

## Run it

```bash
pip install -r requirements.txt
export MP_API_KEY=<your Materials Project API key>
bash run_all.sh          # runs stages 1 → 4
```

Each stage can also be run on its own (`run_stage1_pipeline.py` … `run_stage4_validation.py`).
Outputs land in `outputs/`, `outputs_stage2/`, `outputs_stage3/` and `outputs_stage4/`.

## Repository layout

| Path | What it does |
|------|--------------|
| `data_collection.py`, `system_dataset_loader.py` | Materials Project queries and caching |
| `feature_engineering.py`, `stage2_feature_engineering.py` | Physics-informed descriptors and mismatch features |
| `label_generation.py`, `model_training.py`, `evaluation.py` | Stage 1 scoring, ensemble training, CV |
| `stage2_*.py` | Pair generation, interfacial-risk model, ranking |
| `stage3_*.py` | Objective matrix, ε-dominance Pareto optimiser, plots |
| `stage4_doe_validator.py` | DOE hard-constraint checks |
| `figure1*_*.py` | Report figures (property distributions, ablation, ranking stability) |
| `test_*.py` | Unit tests for data collection and normalisation |

## Author

**Kritik Gupta** · IIT Kanpur · [LinkedIn](https://www.linkedin.com/in/kritik-gupta-535a9a2b8/)
