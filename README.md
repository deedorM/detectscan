# Facial Recognition

Finds a specific person in a group photo, then marks their eyes and pupils.

The result window marks the photo like this:

- **Yellow box**: a face that is not the target
- **Green box**: the target person
- **Blue boxes**: the target's eyes
- **Red circles**: the target's pupils

## How it works

1. **Face detection.** OpenCV's Haar cascade finds face boxes. The eye cascade then searches the top 60% of each box. Boxes with no eyes are dropped as false detections, such as a neck or a shirt pattern.
2. **Recognition.** [face_recognition](https://github.com/ageitgey/face_recognition) turns each face into a 128-number encoding and compares it with the target photo.
3. **Pupil detection.** For the target's eyes, the edges of each eye box are skipped, because they often contain hair or lashes. Pixels within 20 grey levels of the darkest pixel count as dark, and the dark area nearest the middle of the eye is taken as the pupil.

## Requirements

- Python 3.10 or newer
- `face_recognition` depends on [dlib](http://dlib.net/). On Windows, dlib needs CMake and the Visual Studio C++ build tools to install.

## Setup

You only need to do the setup once. Run every command in a terminal that is open in the project folder (the folder that contains this README).

1. **Check your Python version.**

   ```bash
   python --version
   ```

   You should see `Python 3.10` or newer. If you see an older version or an error, install Python from [python.org](https://www.python.org/downloads/) first.

2. **Create a virtual environment.** This makes a folder called `.venv` that keeps this project's libraries separate from the rest of your computer.

   ```bash
   python -m venv .venv
   ```

3. **Turn on the virtual environment.** Use the command for your system:

   | System | Command |
   |---|---|
   | Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
   | Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
   | macOS / Linux | `source .venv/bin/activate` |

   When it is on, `(.venv)` appears at the start of the terminal line. You need to turn it on again every time you open a new terminal.

   If PowerShell says that running scripts is disabled, run this once and then try again:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```

4. **Update pip.** pip is the tool that installs Python libraries.

   ```bash
   python -m pip install --upgrade pip
   ```

5. **Install the libraries.**

   ```bash
   pip install -r requirements.txt
   ```

   This installs OpenCV and `face_recognition`, and can take several minutes because dlib has to be built. If it fails with an error about CMake or a C++ compiler, install the tools listed under [Requirements](#requirements) and run this step again.

## Usage

Make sure the virtual environment is on (you can see `(.venv)` in the terminal) before you run these commands.

### Run with the sample photos

```bash
python -m facial_recognition
```

What happens:

1. The app loads `data/target_photo.png` (the person to find) and `data/group_photo.png` (the group to search).
2. The terminal prints how many faces it found and how many match the target, in the form `Faces found: <number>. Target matches: <number>.`
3. A window opens with the marked-up group photo.
4. Press any key while the window is selected to close it. The app then ends.

### Run with your own photos

```bash
python -m facial_recognition --target-photo me.png --group-photo party.png --output output/result.png
```

- Replace `me.png` with the path to a photo of the person you want to find. Use a photo with one clear face. If it has more than one face, the app uses the first face it finds.
- Replace `party.png` with the path to the group photo to search.
- `--output output/result.png` saves the marked-up image to that path. The `output` folder is created if it does not exist. Leave this option out if you do not want to save the image.

If the app cannot open a photo, or finds no face in the target photo, it prints `Error:` with the reason and stops.

### Options

| Option | Description | Default |
|---|---|---|
| `--target-photo` | Photo of the person to find | `data/target_photo.png` |
| `--group-photo` | Group photo to search | `data/group_photo.png` |
| `--tolerance` | Match strictness; lower is stricter | `0.5` |
| `--output` | Save the annotated image to this path | not saved |
| `--no-show` | Do not open a preview window | window opens |

## Tests

The tests check that the app finds the target in the sample photos and handles a missing photo correctly.

1. **Install the test tools.** This installs pytest, plus everything in `requirements.txt`.

   ```bash
   pip install -r requirements-dev.txt
   ```

2. **Run the tests.**

   ```bash
   python -m pytest
   ```

   If everything works, the last line says how many tests passed, for example `6 passed`. If a test fails, pytest prints which test failed and why.

## Project structure

```
facial_recognition/
    __init__.py      Package exports
    __main__.py      Command-line interface
    detection.py     Detection, recognition and drawing
tests/
    conftest.py      Deletes temporary files after a test run
    test_detection.py
data/                Sample target and group photos
```

## Limitations

- Haar cascades work best on faces looking straight at the camera.
- Pupil detection is less reliable on small or blurry faces.
