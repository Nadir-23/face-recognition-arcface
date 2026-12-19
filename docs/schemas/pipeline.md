# Verification Pipeline Schema

End-to-end data flow for 1:1 face verification.

```mermaid
flowchart LR
    A[Image A<br/>BGR] --> C1[Detect + Prepare A]
    B[Image B<br/>BGR] --> C2[Detect + Prepare B]

    C1 --> D1{Landmarks A?}
    D1 -->|Yes 5-point| E1[Similarity Align A<br/>align_face → 112×112]
    D1 -->|No| F1[Crop + Resize A<br/>crop_face → 112×112]

    C2 --> D2{Landmarks B?}
    D2 -->|Yes 5-point| E2[Similarity Align B<br/>align_face → 112×112]
    D2 -->|No| F2[Crop + Resize B<br/>crop_face → 112×112]

    E1 --> G1["To Tensor A<br/>BGR→RGB, /255→[-1,1]<br/>(1,3,112,112)"]
    F1 --> G1
    E2 --> G2["To Tensor B<br/>BGR→RGB, /255→[-1,1]<br/>(1,3,112,112)"]
    F2 --> G2

    G1 --> H[IResNet Backbone<br/>r18 / r34 / r50 / r100]
    G2 --> H
    H --> I[L2 Normalize<br/>512-d embedding]

    I --> J[emb_A]
    I --> K[emb_B]

    J --> L["Cosine Similarity<br/>score ∈ [-1, 1]"]
    K --> L

    L --> M{score ≥ threshold?}
    M -->|Yes| N[MATCH]
    M -->|No| O[NON-MATCH]
```

## Stages

1. **Detection** — RetinaFace (with 5 landmarks) or OpenCV Haar fallback; keep largest face.
2. **Preprocessing** (`prepare_face`) — affine align to `ARCFACE_TEMPLATE` (112×112) if landmarks exist, else margin crop + resize.
3. **Embedding** (`FaceEmbedder.embed`) — `to_tensor` (BGR→RGB, normalize to [-1, 1]) → IResNet forward → 512-d vector, L2-normalized.
4. **Decision** — cosine similarity vs threshold (calibrated at EER via `evaluation.py`; UI default is a placeholder).
