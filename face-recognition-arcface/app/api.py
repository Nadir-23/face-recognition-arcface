"""Optional FastAPI service.  Run: uvicorn app.api:app --reload"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from src.detection import detect_main_face
from src.embedding import FaceEmbedder
from src.preprocessing import prepare_face
from src.similarity import cosine_similarity

app = FastAPI(title="Face Verification API")
embedder = FaceEmbedder("models/pretrained_model/backbone.pth", "r18")


def _embed(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    face = detect_main_face(img) if img is not None else None
    if face is None:
        raise HTTPException(422, "No face detected")
    return embedder.embed(prepare_face(img, face))


@app.post("/verify")
async def verify(image_a: UploadFile = File(...), image_b: UploadFile = File(...)):
    score = cosine_similarity(_embed(await image_a.read()), _embed(await image_b.read()))
    return {"cosine_similarity": score}
