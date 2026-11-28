from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Model path
model_path = "models/pose_landmarker_full.task"

# Configure PoseLandmarker
base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

pose_connections = vision.PoseLandmarksConnections.POSE_LANDMARKS