import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import math

from config import pose_connections,model_path,options,base_options
from pose.landmarks import landmark_groups,landmark_names,selected_landmarks
from pose.utilities import get_angle_if_visible,get_distance_if_visible,get_visible_midpoint
from pose.form_assessment import assess_form
from viz.drawing import draw_form_visualization

# run the video

# Initialize webcam
#cap = cv2.VideoCapture('videos\\2.mp4')
cap = cv2.VideoCapture(0)

# Curl Counter variables
counter = 0 
stage = None

timestamps = []
shoulder_y_values = []
hip_y_values = []

rep_durations = []
rep_times = []
previous_counter = 0

previous_shoulder_y = None
previous_hip_y = None
previous_timestamp = None

shoulder_speed_list = []
hip_speed_list = []
speed_timestamps = []

with vision.PoseLandmarker.create_from_options(options) as landmarker:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break
        

        # Convert BGR to RGB 
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect pose
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        #timestamp_ms = int((frame_number - 1) * 1000 / fps)
        timestamp_ms = time.monotonic_ns() // 1_000_000

        results = landmarker.detect_for_video(
            mp_image, timestamp_ms
        )
        
        h, w, _ = frame.shape

        if results.pose_landmarks:

            pose = results.pose_landmarks[0]

            # Condition 1: Shoulder angle
            left_shoulder_angle = get_angle_if_visible(
                pose, landmark_names,
                [f"LEFT_ELBOW", f"LEFT_SHOULDER", f"LEFT_HIP"],
                w, h
            )

            right_shoulder_angle = get_angle_if_visible(
                pose, landmark_names,
                [f"RIGHT_ELBOW", f"RIGHT_SHOULDER", f"RIGHT_HIP"],
                w, h
            )
            # Condition 2:Hip angle - body line
            left_hip_angle = get_angle_if_visible(
                pose, landmark_names,
                [f"LEFT_SHOULDER", f"LEFT_HIP", f"LEFT_ANKLE"],
                w, h
            )

            right_hip_angle = get_angle_if_visible(
                pose, landmark_names,
                [f"RIGHT_SHOULDER", f"RIGHT_HIP", f"RIGHT_ANKLE"],
                w, h
            )

            # Condition 3: Wrist width > Shoulder width
            shoulder_width = get_distance_if_visible(
                pose, landmark_names,
                [f"LEFT_SHOULDER", f"RIGHT_SHOULDER"],
                w, h
            )

            wrist_width = get_distance_if_visible(
                pose, landmark_names,
                [f"LEFT_WRIST", f"RIGHT_WRIST"],
                w, h
            )
                        

            # Condition 4 : Chest should not touch the ground

            # shoulder elbow wrist angle should not be less than 68 otherwise going too low
            right_elbow_flexion_angle = get_angle_if_visible(
                pose, landmark_names,
                [f"RIGHT_WRIST",f"RIGHT_ELBOW", f"RIGHT_SHOULDER"],
                w, h
            )            

            left_elbow_flexion_angle = get_angle_if_visible(
                pose, landmark_names,
                [f"LEFT_WRIST",f"LEFT_ELBOW", f"LEFT_SHOULDER"],
                w, h
            ) 

            # shoulders should not drop too below the elbow other strain on shoulders
            shoulder_midpoint = get_visible_midpoint(pose, landmark_names,'LEFT_SHOULDER', 'RIGHT_SHOULDER', w, h)
            elbow_midpoint = get_visible_midpoint(pose, landmark_names,'LEFT_ELBOW', 'RIGHT_ELBOW', w, h)
            # so that both midpoints don't overlap and one becomes none
            if elbow_midpoint is not None:
                elbow_midpoint = (elbow_midpoint[0] + 10,elbow_midpoint[1])

            shoulder_elbow_diff = (
                elbow_midpoint[1]-shoulder_midpoint[1] 
                if shoulder_midpoint is not None and elbow_midpoint is not None
                else None
            )


            # chin tucked forward 
            ear_midpoint = get_visible_midpoint(pose, landmark_names,'LEFT_EAR', 'RIGHT_EAR', w, h)
            # so that both midpoints don't overlap and one becomes none
            if ear_midpoint is not None:
                ear_midpoint = (ear_midpoint[0],ear_midpoint[1]+10)

            shoulder_ear_diff = (
                shoulder_midpoint[0]-ear_midpoint[0] 
                if shoulder_midpoint is not None and ear_midpoint is not None
                else None
            )


            # Condition 5 : torso and hips must do down at the same speed

            # hip and shoulder speed analysis
            if pose:
                ls = pose[landmark_names.index("LEFT_SHOULDER")]
                rs = pose[landmark_names.index("RIGHT_SHOULDER")]
                lh = pose[landmark_names.index("LEFT_HIP")]
                rh = pose[landmark_names.index("RIGHT_HIP")]
                shoulder_visible = ls.visibility > 0.4 or rs.visibility > 0.4
                hip_visible = lh.visibility > 0.4 or rh.visibility > 0.4
                if shoulder_visible and hip_visible:
                    shoulder_y = np.mean([
                        lm.y for lm in [ls, rs] if lm.visibility > 0.4
                    ])
                    hip_y = np.mean([
                        lm.y for lm in [lh, rh] if lm.visibility > 0.4
                    ])
                    timestamp_s = timestamp_ms / 1000
                    timestamps.append(timestamp_s)
                    shoulder_y_values.append(shoulder_y)
                    hip_y_values.append(hip_y)
                    # Calculate speeds
                    if previous_shoulder_y is not None:
                        dt = timestamp_s - previous_timestamp
                        if dt > 0:
                            shoulder_speed = (
                                shoulder_y - previous_shoulder_y
                            ) / dt
                            hip_speed = (
                                hip_y - previous_hip_y
                            ) / dt
                            speed_timestamps.append(timestamp_s)
                            shoulder_speed_list.append(shoulder_speed)
                            hip_speed_list.append(hip_speed)

                    # Update previous measurements only for valid frames
                    previous_shoulder_y = shoulder_y
                    previous_hip_y = hip_y
                    previous_timestamp = timestamp_s

                else:
                    # Reset so we don't calculate speed across missing landmarks
                    previous_shoulder_y = None
                    previous_hip_y = None
                    previous_timestamp = None

        # Assess overall form
        overall,statuses = assess_form(left_shoulder_angle,right_shoulder_angle,
                              left_hip_angle,right_hip_angle,
                              shoulder_width,wrist_width,
                              left_elbow_flexion_angle,right_elbow_flexion_angle,
                              shoulder_elbow_diff,
                              shoulder_ear_diff
                              )

        if overall == "GOOD FORM":
            overall_color = (0, 255, 0)
        elif overall == "BAD FORM":
            overall_color = (0, 0, 255)
        elif overall == "INSUFFICIENT DATA":
            overall_color = (128, 128, 128)
            
        # Draw visualization
        draw_form_visualization(
            frame,
            pose,
            landmark_names,
            landmark_groups,
            left_shoulder_angle,right_shoulder_angle,
            left_hip_angle,right_hip_angle,
            wrist_width,
            shoulder_midpoint,elbow_midpoint,
            left_elbow_flexion_angle,right_elbow_flexion_angle,
            shoulder_elbow_diff,
            shoulder_ear_diff,
            ear_midpoint,
            overall,
            overall_color,
            statuses
        )
        
        cv2.imshow("Pose Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()