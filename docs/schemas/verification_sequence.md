# Verification Sequence Schema

Runtime interaction for a single verification request (UI or API).

```mermaid
sequenceDiagram
    participant C as Client
    participant A as app layer
    participant D as detection
    participant P as preprocessing
    participant E as embedding
    participant S as similarity

    C->>A: upload image_a, image_b (+ threshold)
    A->>D: detect_main_face(img_a)
    D-->>A: Face(box, landmarks, score)
    A->>P: prepare_face(img_a, face_a)
    P-->>A: aligned 112x112 BGR
    A->>E: embed(face_crop)
    E->>E: to_tensor → IResNet → L2 norm
    E-->>A: embedding_a (512,)

    A->>D: detect_main_face(img_b)
    D-->>A: Face(box, landmarks, score)
    A->>P: prepare_face(img_b, face_b)
    P-->>A: aligned 112x112 BGR
    A->>E: embed(face_crop)
    E-->>A: embedding_b (512,)

    A->>S: cosine_similarity(embedding_a, embedding_b)
    S-->>A: score
    alt UI only (Streamlit)
        A->>S: is_match(score, threshold)
        S-->>A: true / false
        A-->>C: score + MATCH / NON-MATCH
    else API only (FastAPI)
        A-->>C: {"cosine_similarity": score}
    end
```

## Notes

- Face embedder is loaded once and cached (`st.cache_resource` in Streamlit; module-level in FastAPI).
- If either face is missing → `422` (API) / UI error; no score returned.
- Threshold decision (`is_match`) runs only in the UI; the API returns the raw cosine score without a match verdict.
