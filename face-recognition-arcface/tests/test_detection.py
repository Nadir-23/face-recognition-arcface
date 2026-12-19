import numpy as np

from src.detection import detect_faces, detect_main_face, _sorted_landmarks
from src.preprocessing import align_face, crop_face, to_tensor


def test_blank_image_has_no_face():
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    assert detect_faces(blank, backend="opencv") == []
    assert detect_main_face(blank, backend="opencv") is None


def test_landmark_ordering():
    lm = {"right_eye": (30, 40), "left_eye": (70, 40), "nose": (50, 60),
          "mouth_right": (35, 80), "mouth_left": (65, 80)}
    out = _sorted_landmarks(lm)
    assert out[0][0] < out[1][0] and out[3][0] < out[4][0]


def test_preprocessing_shapes():
    img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    assert crop_face(img, (50, 50, 200, 200)).shape == (112, 112, 3)
    lm = np.array([[100, 100], [200, 100], [150, 150], [110, 200], [190, 200]], dtype=np.float32)
    assert align_face(img, lm).shape == (112, 112, 3)
    t = to_tensor(np.zeros((112, 112, 3), np.uint8))
    assert tuple(t.shape) == (1, 3, 112, 112) and float(t.min()) == -1.0
