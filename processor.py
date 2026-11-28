
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import options

from pose.landmarks import landmark_groups, landmark_names
from pose.utilities import (
    get_angle_if_visible,
    get_distance_if_visible,
    get_visible_midpoint
)

from pose.form_assessment import assess_form
from viz.drawing import draw_form_visualization



def initialize_state():

    return {
        "timestamps": [],
        "shoulder_y_values": [],
        "hip_y_values": [],

        "speed_timestamps": [],
        "shoulder_speed_list": [],
        "hip_speed_list": [],

        "previous_shoulder_y": None,
        "previous_hip_y": None,
        "previous_timestamp": None
    }


def process_frame(frame, landmarker, timestamp_ms, state):

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect pose
    results = landmarker.detect_for_video(
        mp_image, timestamp_ms
    )

    h, w, _ = frame.shape

    # Initialize measurements for every frame
    pose = None

    left_shoulder_angle = None
    right_shoulder_angle = None

    left_hip_angle = None
    right_hip_angle = None

    shoulder_width = None
    wrist_width = None

    left_elbow_flexion_angle = None
    right_elbow_flexion_angle = None

    shoulder_midpoint = None
    elbow_midpoint = None
    ear_midpoint = None

    shoulder_elbow_diff = None
    shoulder_ear_diff = None

    overall = "INSUFFICIENT DATA"
    statuses = None
    overall_color = (128, 128, 128)

    if results.pose_landmarks:

        pose = results.pose_landmarks[0]

        # Condition 1: Shoulder angles
        left_shoulder_angle = get_angle_if_visible(
            pose, landmark_names,
            ["LEFT_ELBOW", "LEFT_SHOULDER", "LEFT_HIP"],
            w, h
        )

        right_shoulder_angle = get_angle_if_visible(
            pose, landmark_names,
            ["RIGHT_ELBOW", "RIGHT_SHOULDER", "RIGHT_HIP"],
            w, h
        )

        # Condition 2: Hip angles
        left_hip_angle = get_angle_if_visible(
            pose, landmark_names,
            ["LEFT_SHOULDER", "LEFT_HIP", "LEFT_ANKLE"],
            w, h
        )

        right_hip_angle = get_angle_if_visible(
            pose, landmark_names,
            ["RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_ANKLE"],
            w, h
        )

        # Condition 3: Wrist and shoulder width
        shoulder_width = get_distance_if_visible(
            pose, landmark_names,
            ["LEFT_SHOULDER", "RIGHT_SHOULDER"],
            w, h
        )

        wrist_width = get_distance_if_visible(
            pose, landmark_names,
            ["LEFT_WRIST", "RIGHT_WRIST"],
            w, h
        )

        # Condition 4: Elbow flexion
        right_elbow_flexion_angle = get_angle_if_visible(
            pose, landmark_names,
            ["RIGHT_WRIST", "RIGHT_ELBOW", "RIGHT_SHOULDER"],
            w, h
        )

        left_elbow_flexion_angle = get_angle_if_visible(
            pose, landmark_names,
            ["LEFT_WRIST", "LEFT_ELBOW", "LEFT_SHOULDER"],
            w, h
        )

        # Shoulder and elbow midpoints
        shoulder_midpoint = get_visible_midpoint(
            pose, landmark_names,
            "LEFT_SHOULDER", "RIGHT_SHOULDER", w, h
        )

        elbow_midpoint = get_visible_midpoint(
            pose, landmark_names,
            "LEFT_ELBOW", "RIGHT_ELBOW", w, h
        )

        if elbow_midpoint is not None:
            elbow_midpoint = (
                elbow_midpoint[0] + 10,
                elbow_midpoint[1]
            )

        shoulder_elbow_diff = (
            elbow_midpoint[1] - shoulder_midpoint[1]
            if shoulder_midpoint is not None
            and elbow_midpoint is not None
            else None
        )

        # Ear midpoint
        ear_midpoint = get_visible_midpoint(
            pose, landmark_names,
            "LEFT_EAR", "RIGHT_EAR", w, h
        )

        if ear_midpoint is not None:
            ear_midpoint = (
                ear_midpoint[0],
                ear_midpoint[1] + 10
            )

        shoulder_ear_diff = (
            shoulder_midpoint[0] - ear_midpoint[0]
            if shoulder_midpoint is not None
            and ear_midpoint is not None
            else None
        )


        # Condition 5: Shoulder and hip movement speed

        ls = pose[landmark_names.index("LEFT_SHOULDER")]
        rs = pose[landmark_names.index("RIGHT_SHOULDER")]
        lh = pose[landmark_names.index("LEFT_HIP")]
        rh = pose[landmark_names.index("RIGHT_HIP")]

        shoulder_visible = (
            ls.visibility > 0.4 or rs.visibility > 0.4
        )

        hip_visible = (
            lh.visibility > 0.4 or rh.visibility > 0.4
        )

        if shoulder_visible and hip_visible:

            shoulder_y = np.mean([
                lm.y for lm in [ls, rs]
                if lm.visibility > 0.4
            ])

            hip_y = np.mean([
                lm.y for lm in [lh, rh]
                if lm.visibility > 0.4
            ])

            timestamp_s = timestamp_ms / 1000

            state["timestamps"].append(timestamp_s)
            state["shoulder_y_values"].append(shoulder_y)
            state["hip_y_values"].append(hip_y)

            # Calculate speeds
            if state["previous_shoulder_y"] is not None:

                dt = timestamp_s - state["previous_timestamp"]

                if dt > 0:

                    shoulder_speed = (
                        shoulder_y - state["previous_shoulder_y"]
                    ) / dt

                    hip_speed = (
                        hip_y - state["previous_hip_y"]
                    ) / dt

                    state["speed_timestamps"].append(timestamp_s)
                    state["shoulder_speed_list"].append(shoulder_speed)
                    state["hip_speed_list"].append(hip_speed)

            # Update previous measurements
            state["previous_shoulder_y"] = shoulder_y
            state["previous_hip_y"] = hip_y
            state["previous_timestamp"] = timestamp_s

        else:

            # Reset when landmarks are unavailable
            state["previous_shoulder_y"] = None
            state["previous_hip_y"] = None
            state["previous_timestamp"] = None


    
    if pose is not None:

        # Assess overall form
        overall, statuses = assess_form(
            left_shoulder_angle,
            right_shoulder_angle,
            left_hip_angle,
            right_hip_angle,
            shoulder_width,
            wrist_width,
            left_elbow_flexion_angle,
            right_elbow_flexion_angle,
            shoulder_elbow_diff,
            shoulder_ear_diff
        )

        if overall == "GOOD FORM":
            overall_color = (0, 255, 0)

        elif overall == "BAD FORM":
            overall_color = (0, 0, 255)

        else:
            overall_color = (128, 128, 128)

        # Draw visualization
        draw_form_visualization(
            frame,
            pose,
            landmark_names,
            landmark_groups,
            left_shoulder_angle,
            right_shoulder_angle,
            left_hip_angle,
            right_hip_angle,
            wrist_width,
            shoulder_midpoint,
            elbow_midpoint,
            left_elbow_flexion_angle,
            right_elbow_flexion_angle,
            shoulder_elbow_diff,
            shoulder_ear_diff,
            ear_midpoint,
            overall,
            overall_color,
            statuses
        )

    else:
        cv2.putText(
            frame,
            "No pose detected",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (128, 128, 128),
            2
        )

    return frame

def process_video(input_path, output_path):

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise FileNotFoundError(input_path)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise ValueError("Unable to determine video FPS")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not out.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video")

    state = initialize_state()
    frame_number = 0

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:

            while cap.isOpened():

                success, frame = cap.read()

                if not success:
                    break

                timestamp_ms = int(frame_number * 1000 / fps)
                frame_number += 1

                annotated_frame = process_frame(
                    frame,
                    landmarker,
                    timestamp_ms,
                    state
                )

                out.write(annotated_frame)

    finally:
        cap.release()
        out.release()

    return {
        "output_path": output_path,
        **state
    }
