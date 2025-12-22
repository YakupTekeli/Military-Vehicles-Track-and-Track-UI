# Military Vehicles Tracking

This project is an image processing system developed to detect and track military vehicles and personnel. It uses **YOLOv5** and **DeepSort** algorithms to perform real-time tracking on video feeds.

## Result

<div align="center">
  <video src="https://github.com/user-attachments/assets/PLACEHOLDER_FOR_VIDEO_IF_UPLOADED_MANUALLY" width="100%" controls autoplay loop muted></video>
  <br>
  <!-- Since raw GitHub video embedding can be tricky, we also provide a direct link -->
  <a href="Military_Vehicles_Tracking/test_video_result.mp4">Click to Watch Result Video</a>
</div>

*Note: The video file `test_video_result.mp4` is included in the repository.*

## Features

- **Object Detection**: Detects vehicles and personnel using a custom YOLOv5 model.
- **Object Tracking**: Stable ID assignment and tracking using the DeepSort algorithm.
- **Lock-On System**: Click-to-lock functionality to focus on specific targets.
- **HUD (Head-Up Display)**: Crosshair targeting, target information overlay, and lock-on animations.
- **View Modes**: Toggle between Standard and Black & White (simulated thermal view) modes.

## Model Statistics

The following charts demonstrate the performance of the `person_military_seperate_YOLOv5l` model:

<p align="center">
  <img src="Military_Vehicles_Tracking/YOLOv5_runs/person_military_seperate_YOLOv5l/results.png" width="800" title="Training Results">
</p>

### Confusion Matrix & Curves

<div align="center">
  <img src="Military_Vehicles_Tracking/YOLOv5_runs/person_military_seperate_YOLOv5l/confusion_matrix.png" width="45%" title="Confusion Matrix">
  <img src="Military_Vehicles_Tracking/YOLOv5_runs/person_military_seperate_YOLOv5l/F1_curve.png" width="45%" title="F1 Curve">
</div>
<div align="center">
    <img src="Military_Vehicles_Tracking/YOLOv5_runs/person_military_seperate_YOLOv5l/PR_curve.png" width="45%" title="PR Curve">
</div>

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YakupTekeli/Military_Vehicles_Tracking.git
   cd Military_Vehicles_Tracking
   ```

2. Create and activate a virtual environment:
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install requirements:
   ```bash
   pip install -r requirements.txt
   # Or manually:
   pip install torch opencv-python pandas tqdm ultralytics
   ```

## Usage

Run the main script from the project root:

```powershell
python Military_Vehicles_Tracking/main.py
```

### Controls

- **Left Mouse Click**: Select and Lock-on to a target.
- **U**: Unlock target.
- **L**: Toggle Black/White mode.
- **ESC**: Exit.

## File Structure

- `Military_Vehicles_Tracking/`: Main project directory.
  - `main.py`: Main entry point.
  - `src/`: Helper modules (Video, Tracker, HUD).
  - `YOLOv5_runs/`: Model training outputs.
