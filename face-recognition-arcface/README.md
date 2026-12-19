# Face Recognition & Verification using ArcFace

Educational face verification (1:1) prototype: detection -> alignment -> IResNet/ArcFace embedding -> cosine similarity -> calibrated threshold.

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
Download a pretrained ArcFace backbone (insightface `arcface_torch`, e.g. ms1mv3 r50 `backbone.pth`) into `models/pretrained_model/` and respect its license.

## Run
```bash
streamlit run app/streamlit_app.py
python -m src.evaluation --pairs data/processed/test_pairs.csv   # pairs CSV: path_a,path_b,label
pytest
uvicorn app.api:app --reload                                      # optional API
```

## Notes
- Threshold in the UI is a placeholder; calibrate with `src/evaluation.py` on validation data.
- Biometric data is sensitive: use only consented images; not for surveillance or consequential decisions.
