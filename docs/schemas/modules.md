# Module Dependency Schema

Internal imports between project modules.

```mermaid
flowchart TB
    subgraph app
        SA[streamlit_app.py]
        API[api.py]
    end

    subgraph src
        DET[detection.py]
        PRE[preprocessing.py]
        EMB[embedding.py]
        SIM[similarity.py]
        EVAL[evaluation.py]
    end

    SA --> DET
    SA --> EMB
    SA --> PRE
    SA --> SIM

    API --> DET
    API --> EMB
    API --> PRE
    API --> SIM

    EMB -->|to_tensor| PRE
    EVAL --> DET
    EVAL --> PRE
    EVAL --> SIM
    EVAL -->|FaceEmbedder| EMB
```

## Responsibilities

| Module | Exports | Depends on |
|--------|---------|------------|
| `detection.py` | `Face`, `detect_faces`, `detect_main_face` | — |
| `preprocessing.py` | `ARCFACE_TEMPLATE`, `align_face`, `crop_face`, `prepare_face`, `to_tensor` | — |
| `embedding.py` | `IBasicBlock`, `IResNet`, `ARCHS`, `FaceEmbedder` | `preprocessing.to_tensor` |
| `similarity.py` | `cosine_similarity`, `is_match` | — |
| `evaluation.py` | `compute_scores`, `calibrate_threshold`, `compute_metrics`, `save_roc_plot` | `detection`, `preprocessing`, `similarity`; `embedding` (CLI / `__main__` only) |

`detection`, `preprocessing`, and `similarity` are leaf modules (no internal deps).
