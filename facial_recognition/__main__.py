"""Command-line entry point: ``python -m facial_recognition``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    _venv = PROJECT_DIR / "venv313"
    _venv_python = _venv / "Scripts" / "python.exe"
    if _venv_python.exists() and Path(sys.prefix).resolve() != _venv.resolve():
        import subprocess

        sys.exit(subprocess.call([str(_venv_python), str(Path(__file__).resolve()), *sys.argv[1:]]))

import cv2 as cv

if not __package__:
    sys.path.insert(0, str(PROJECT_DIR))

from facial_recognition.detection import find_target

DATA_DIR = PROJECT_DIR / "data"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="facial_recognition",
        description="Find a target person in a group photo and mark their eyes and pupils.",
    )
    parser.add_argument("--target-photo", type=Path, default=DATA_DIR / "target_photo.png",
                        help="photo of the person to find (default: data/target_photo.png)")
    parser.add_argument("--group-photo", type=Path, default=DATA_DIR / "group_photo.png",
                        help="group photo to search (default: data/group_photo.png)")
    parser.add_argument("--tolerance", type=float, default=0.5,
                        help="match strictness, lower is stricter (default: 0.5)")
    parser.add_argument("--output", type=Path, help="save the annotated image to this path")
    parser.add_argument("--no-show", action="store_true", help="do not open a preview window")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        image, faces = find_target(args.target_photo, args.group_photo, args.tolerance)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    targets = sum(face.is_target for face in faces)
    print(f"Faces found: {len(faces)}. Target matches: {targets}.")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(args.output), image)
        print(f"Saved: {args.output}")

    if not args.no_show:
        cv.imshow("Facial Recognition", image)
        cv.waitKey(0)
        cv.destroyAllWindows()

    return 0

if __name__ == "__main__":
    sys.exit(main())