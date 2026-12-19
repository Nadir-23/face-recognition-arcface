# Architecture Schema

High-level system architecture of the ArcFace face verification prototype.

```mermaid
flowchart TB
    subgraph Clients
        UI["Streamlit UI<br/>app/streamlit_app.py"]
        CLI["CLI Evaluation<br/>src/evaluation.py"]
        EXT[External Client]
    end

    subgraph AppLayer["App Layer"]
        API["FastAPI Service<br/>app/api.py"]
    end

    subgraph Core["Core Library — src/"]
        DET["detection.py<br/>RetinaFace / OpenCV Haar"]
        PRE["preprocessing.py<br/>Align + Crop + ToTensor"]
        EMB["embedding.py<br/>IResNet + FaceEmbedder"]
        SIM["similarity.py<br/>Cosine + Threshold"]
        EVAL["evaluation.py<br/>Metrics + EER Calibration"]
    end

    subgraph Assets
        W[models/pretrained_model/backbone.pth]
        T[ARCFACE_TEMPLATE 112x112]
        D[data/processed/test_pairs.csv]
        R[results/metrics + visualizations]
    end

    UI --> DET
    UI --> PRE
    UI --> EMB
    UI --> SIM
    CLI --> EVAL
    EXT -->|POST /verify| API
    API --> DET
    API --> PRE
    API --> EMB
    API --> SIM

    DET --> PRE
    PRE --> EMB
    EMB --> SIM
    EVAL --> DET
    EVAL --> PRE
    EVAL --> EMB
    EVAL --> SIM

    W --> EMB
    T --> PRE
    D --> EVAL
    EVAL --> R
```

## Layers

| Layer | Components | Role |
|-------|-----------|------|
| Clients | Streamlit, CLI, external | User entry points |
| App | FastAPI | Optional HTTP verification service |
| Core | `src/*` | Detection, alignment, embedding, similarity, evaluation |
| Assets | weights, template, pairs CSV, results | Model + data artifacts |
