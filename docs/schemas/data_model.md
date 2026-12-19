# Data Model Schema

Core data structures and artifacts.

```mermaid
erDiagram
    Face {
        tuple box "x1,y1,x2,y2"
        array landmarks "5x2 optional"
        float score "default 1.0"
    }

    Embedding {
        int dim "512"
        string norm "L2"
        string dtype "float32/64"
    }

    PairRow {
        string path_a "image path"
        string path_b "image path"
        int label "1=same 0=diff"
    }

    Metrics {
        float threshold
        float accuracy
        float precision
        float recall
        float FAR
        float FRR
        float EER
        float ROC_AUC
    }

    Face ||--o| Embedding : "prepare_face → embed"
    PairRow ||--o{ Face : "two images"
    PairRow ||--o{ Embedding : "two embeddings"
    PairRow }o--|| Metrics : "scores aggregated"
```

Note: `Embedding` and `PairRow` are conceptual (no dedicated classes); `Metrics` is the dict returned by `compute_metrics`.

## Structures

| Name | Location | Definition |
|------|----------|------------|
| `Face` | `src/detection.py` | dataclass: `box`, `landmarks` (5×2), `score` |
| Embedding | `src/embedding.py` | 512-d L2-normalized vector from `FaceEmbedder.embed` |
| `PairRow` | pairs CSV | `path_a,path_b,label` |
| `Metrics` | `src/evaluation.py` | dict from `compute_metrics` |
| `ARCFACE_TEMPLATE` | `src/preprocessing.py` | 5-point 112×112 landmark template |

## IResNet variants (`ARCHS`)

| Key | Layers `(l1,l2,l3,l4)` |
|-----|------------------------|
| r18 | (2, 2, 2, 2) |
| r34 | (3, 4, 6, 3) |
| r50 | (3, 4, 14, 3) |
| r100 | (3, 13, 30, 3) |
