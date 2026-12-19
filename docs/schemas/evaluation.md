# Evaluation & Threshold Calibration Schema

Offline metrics pipeline (`src/evaluation.py`).

```mermaid
flowchart TB
    CSV["test_pairs.csv<br/>path_a,path_b,label<br/>label: 1=same, 0=different"] --> LOOP

    subgraph LOOP["For each pair"]
        RA[read image A] --> DA[detect + prepare + embed]
        RB[read image B] --> DB[detect + prepare + embed]
        DA --> COS[cosine score]
        DB --> COS
    end

    LOOP -->|skip if no face| S["scores[]"]
    LOOP -->|skip if no face| L["labels[]"]

    S --> CAL["calibrate_threshold (optional)<br/>EER min of abs FNR−FPR<br/>skipped if --threshold given"]
    L --> CAL
    CAL --> T[threshold*]

    S --> M[compute_metrics]
    L --> M
    T --> M

    M --> OUT1[results/metrics/metrics.json]
    S --> ROC[save_roc_plot]
    L --> ROC
    ROC --> OUT2[results/visualizations/roc.png]
```

## Outputs

| File | Content |
|------|---------|
| `results/metrics/metrics.json` | threshold, accuracy, precision, recall, FAR, FRR, EER, ROC_AUC |
| `results/visualizations/roc.png` | ROC curve plot |

## Run

```bash
python -m src.evaluation --pairs data/processed/test_pairs.csv
```
