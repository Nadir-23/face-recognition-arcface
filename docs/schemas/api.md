# API Schema

FastAPI service contract (`app/api.py`).

```mermaid
flowchart LR
    subgraph HTTP
        P[POST /verify]
    end

    P --> F1[FormData image_a: file]
    P --> F2[FormData image_b: file]

    F1 --> DEC[decode → detect → align → embed]
    F2 --> DEC

    DEC --> COS[cosine_similarity]
    COS --> JSON

    subgraph JSON
        R["{\"cosine_similarity\": float}"]
    end

    ERR[HTTP 422<br/>No face detected] --> DEC
```

## Endpoint

| Method | Path | Body | Success | Error |
|--------|------|------|---------|-------|
| POST | `/verify` | `multipart/form-data`: `image_a`, `image_b` | `{"cosine_similarity": number}` | `422` if no face in either image |

## Startup

- Loads `FaceEmbedder("models/pretrained_model/backbone.pth", "r18")` at import time.
- Run: `uvicorn app.api:app --reload`
