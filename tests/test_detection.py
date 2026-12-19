import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_DIR))

from facial_recognition.__main__ import main
from facial_recognition.detection import find_pupil, find_target, load_cascade, to_face_location

DATA_DIR = PROJECT_DIR / "data"


def test_to_face_location_converts_box_order():
    assert to_face_location((10, 20, 30, 40)) == (20, 40, 60, 10)


def test_load_cascade_rejects_unknown_file():
    with pytest.raises(FileNotFoundError):
        load_cascade("does_not_exist.xml")


def test_find_pupil_ignores_dark_corner():
    gray = np.full((40, 40), 200, dtype=np.uint8)
    gray[0:6, 0:6] = 0
    gray[17:23, 17:23] = 30
    pupil = find_pupil(gray, (0, 0, 40, 40))
    assert pupil is not None
    assert abs(pupil.centre[0] - 20) <= 2
    assert abs(pupil.centre[1] - 20) <= 2


def test_find_pupil_returns_none_for_box_outside_image():
    gray = np.full((10, 10), 200, dtype=np.uint8)
    assert find_pupil(gray, (20, 20, 8, 8)) is None


def test_sample_photos_find_one_target_with_two_eyes():
    image, faces = find_target(DATA_DIR / "target_photo.png", DATA_DIR / "group_photo.png")
    targets = [face for face in faces if face.is_target]
    assert image.ndim == 3
    assert len(faces) == 15
    assert len(targets) == 1
    assert len(targets[0].eyes) == 2


def test_main_reports_missing_file(tmp_path, capsys):
    exit_code = main(["--target-photo", str(tmp_path / "missing.png"), "--no-show"])
    assert exit_code == 1
    assert "Error" in capsys.readouterr().err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))