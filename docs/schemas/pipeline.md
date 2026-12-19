# Verification Pipeline Schema

End-to-end data flow for 1:1 face verification.

```mermaid
flowchart LR
    A[Image A<br/>BGR] --> B[Image B<br/>BGR]

    B --> C[Face Detection<br/>detect_main_face]
    A --> C

    C --> D{Landmarks?}
    D -->|Yes 5-point| E[Similarity Align<br/>align_face → 112×112]
    D -->|No| F[Crop + Resize<br/>crop_face → 112×112]

    E --> G[To Tensor<br/>BGR→RGB, /255→[-1,1]<br/>(1,3,112,112)]
    F --> G

    G --> H[IResNet Backbone<br/>r18 / r34 / r50 / r100]
    H --> I[L2 Normalize<br/>512-d embedding]

    I --> J[emb_A]
    I --> K[emb_B]

    J --> L[Cosine Similarity<br/>score ∈ [-1, 1]]
    K --> L

    L --> M{score ≥ threshold?}
    M -->|Yes| N[MATCH]
    M -->|No| O[NON-MATCH]
```

## Stages

1. **Detection** — RetinaFace (with 5 landmarks) or OpenCV Haar fallback; keep largest face.
2. **Preprocessing** — affine align to `ARCFACE_TEMPLATE` (112×112) or margin crop; BGR→RGB, normalize to [-1, 1].
3. **Embedding** — IResNet forward → 512-d vector, L2-normalized.
4. **Decision** — cosine similarity vs calibrated threshold (EER via `evaluation.py`).
