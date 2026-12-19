import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import streamlit as st

from src.detection import detect_main_face
from src.embedding import FaceEmbedder
from src.preprocessing import prepare_face
from src.similarity import cosine_similarity, is_match

st.set_page_config(page_title="Face Verification (ArcFace)", layout="centered")
st.title("Face Verification with ArcFace")
st.caption("Educational prototype. Use only images you have consent to process. "
           "Not for surveillance or consequential decisions.")

weights = st.sidebar.text_input("Weights path", "models/pretrained_model/backbone.pth")
arch = st.sidebar.selectbox("Architecture", ["r18", "r50", "r34", "r100"])
backend = st.sidebar.selectbox("Detector", ["retinaface", "opencv"])
threshold = st.sidebar.slider("Decision threshold", -1.0, 1.0, 0.35, 0.01,
                              help="Calibrate on validation data (src/evaluation.py); this default is a placeholder.")


@st.cache_resource
def load_embedder(w, a):
    return FaceEmbedder(w, a)


def read(upload):
    return cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)


c1, c2 = st.columns(2)
up_a = c1.file_uploader("Image A", type=["jpg", "jpeg", "png"])
up_b = c2.file_uploader("Image B", type=["jpg", "jpeg", "png"])

if up_a and up_b and st.button("Verify"):
    try:
        embedder = load_embedder(weights, arch)
    except Exception as e:
        st.error(str(e))
        st.stop()

    embs = []
    for col, up, name in ((c1, up_a, "A"), (c2, up_b, "B")):
        img = read(up)
        face = detect_main_face(img, backend)
        if face is None:
            col.error(f"Face {name}: not detected")
            st.stop()
        crop = prepare_face(img, face)
        col.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption=f"Face {name}: detected, aligned")
        embs.append(embedder.embed(crop))

    score = cosine_similarity(*embs)
    st.metric("Cosine similarity", f"{score:.4f}")
    if is_match(score, threshold):
        st.success("Verification: MATCH")
    else:
        st.warning("Verification: NON-MATCH")
