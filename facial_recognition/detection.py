"""Find faces in a group photo and highlight the one that matches a target.

Pipeline:
    1. OpenCV Haar cascades find face boxes, and the eyes inside each box.
       Boxes with no eyes are dropped as false detections.
    2. face_recognition compares every face with the target face.
    3. For the target, each eye is outlined and its pupil is located.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    _venv = Path(__file__).resolve().parent.parent / "venv313"
    _venv_python = _venv / "Scripts" / "python.exe"
    if _venv_python.exists() and Path(sys.prefix).resolve() != _venv.resolve():
        import subprocess

        sys.exit(subprocess.call([str(_venv_python), str(Path(__file__).resolve()), *sys.argv[1:]]))

import warnings
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    import face_recognition

Box = tuple[int, int, int, int]

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
BLUE = (255, 0, 0)
RED = (0, 0, 255)

FACE_CASCADE = "haarcascade_frontalface_default.xml"
EYE_CASCADE = "haarcascade_eye.xml"


@dataclass
class Face:
    """A detected face and the eyes found inside it."""

    box: Box
    eyes: list[Box] = field(default_factory=list)
    is_target: bool = False


@dataclass
class Pupil:
    """A pupil position in whole-image coordinates."""

    centre: tuple[int, int]
    radius: int


def load_cascade(file_name: str) -> cv.CascadeClassifier:
    """Load one of the Haar cascades bundled with OpenCV."""
    cascade = cv.CascadeClassifier(cv.data.haarcascades + file_name)
    if cascade.empty():
        raise FileNotFoundError(f"Could not load Haar cascade: {file_name}")
    return cascade


def to_face_location(box: Box) -> tuple[int, int, int, int]:
    """Convert an OpenCV (x, y, w, h) box to face_recognition's (top, right, bottom, left)."""
    x, y, w, h = box
    return int(y), int(x + w), int(y + h), int(x)


def find_eyes(gray: np.ndarray, box: Box, eye_cascade: cv.CascadeClassifier) -> list[Box]:
    """Return up to two eye boxes, relative to the face box.

    Only the top 60% of the face is searched, so the nose and mouth
    are not mistaken for eyes.
    """
    x, y, w, h = box
    face_top = gray[y:y + int(h * 0.6), x:x + w]
    eyes = eye_cascade.detectMultiScale(
        face_top, scaleFactor=1.05, minNeighbors=5, minSize=(w // 8, w // 8)
    )
    largest = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    return [tuple(int(v) for v in eye) for eye in largest]


def detect_faces(
    gray: np.ndarray,
    face_cascade: cv.CascadeClassifier,
    eye_cascade: cv.CascadeClassifier,
) -> list[Face]:
    """Detect faces and keep only those with at least one eye."""
    boxes = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    faces = []
    for raw_box in boxes:
        box = tuple(int(v) for v in raw_box)
        eyes = find_eyes(gray, box, eye_cascade)
        if eyes:
            faces.append(Face(box=box, eyes=eyes))
    return faces


def encode_target(image_rgb: np.ndarray) -> np.ndarray:
    """Return the face encoding of the first face in the target image."""
    encodings = face_recognition.face_encodings(image_rgb)
    if not encodings:
        raise ValueError("No face found in the target image")
    return encodings[0]


def mark_target(
    image_rgb: np.ndarray,
    faces: list[Face],
    target_encoding: np.ndarray,
    tolerance: float = 0.5,
) -> None:
    """Set ``is_target`` on every face that matches the target encoding."""
    locations = [to_face_location(face.box) for face in faces]
    encodings = face_recognition.face_encodings(image_rgb, locations)
    for face, encoding in zip(faces, encodings):
        face.is_target = bool(
            face_recognition.compare_faces([target_encoding], encoding, tolerance=tolerance)[0]
        )


def find_pupil(gray: np.ndarray, eye_box: Box) -> Pupil | None:
    """Locate the pupil inside an eye box given in whole-image coordinates.

    The edges of the box are skipped because they often contain hair,
    eyebrows or lashes. A pixel counts as dark when it is within 20 levels
    of the darkest pixel, which works in both bright and dim photos. The
    dark area closest to the middle of the eye is taken as the pupil.
    """
    x, y, w, h = eye_box
    margin_x, margin_y = w // 5, h // 4
    left, top = x + margin_x, y + margin_y
    middle = gray[top:y + h - margin_y, left:x + w - margin_x]
    if middle.size == 0:
        return None

    blurred = cv.GaussianBlur(middle, (3, 3), 0)
    darkest = cv.minMaxLoc(blurred)[0]
    _, mask = cv.threshold(blurred, darkest + 20, 255, cv.THRESH_BINARY_INV)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    mid_x, mid_y = middle.shape[1] / 2, middle.shape[0] / 2

    def distance_to_middle(contour: np.ndarray) -> float:
        (cx, cy), _ = cv.minEnclosingCircle(contour)
        return (cx - mid_x) ** 2 + (cy - mid_y) ** 2

    (cx, cy), radius = cv.minEnclosingCircle(min(contours, key=distance_to_middle))
    return Pupil(centre=(left + int(cx), top + int(cy)), radius=max(int(radius), 2))


def draw_results(image_bgr: np.ndarray, gray: np.ndarray, faces: list[Face]) -> None:
    """Draw faces in yellow, and the target with its eyes and pupils."""
    for face in faces:
        x, y, w, h = face.box
        if not face.is_target:
            cv.rectangle(image_bgr, (x, y), (x + w, y + h), YELLOW, 2)
            continue

        cv.rectangle(image_bgr, (x, y), (x + w, y + h), GREEN, 4)
        cv.putText(image_bgr, "Target", (x, max(y - 10, 20)), cv.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)

        for ex, ey, ew, eh in face.eyes:
            eye_box = (x + ex, y + ey, ew, eh)
            cv.rectangle(image_bgr, eye_box[:2], (eye_box[0] + ew, eye_box[1] + eh), BLUE, 2)
            pupil = find_pupil(gray, eye_box)
            if pupil:
                cv.circle(image_bgr, pupil.centre, pupil.radius, RED, 1)


def find_target(
    target_photo_path: str | Path,
    group_photo_path: str | Path,
    tolerance: float = 0.5,
) -> tuple[np.ndarray, list[Face]]:
    """Run the full pipeline and return the annotated BGR image and the faces."""
    face_cascade = load_cascade(FACE_CASCADE)
    eye_cascade = load_cascade(EYE_CASCADE)

    target_encoding = encode_target(face_recognition.load_image_file(target_photo_path))

    group_rgb = face_recognition.load_image_file(group_photo_path)
    image_bgr = cv.cvtColor(group_rgb, cv.COLOR_RGB2BGR)
    gray = cv.cvtColor(image_bgr, cv.COLOR_BGR2GRAY)

    faces = detect_faces(gray, face_cascade, eye_cascade)
    mark_target(group_rgb, faces, target_encoding, tolerance)
    draw_results(image_bgr, gray, faces)
    return image_bgr, faces


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from facial_recognition.__main__ import main

    sys.exit(main())