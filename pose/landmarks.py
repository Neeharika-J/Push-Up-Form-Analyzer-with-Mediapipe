import math

from pose.utilities import calculate_angle


landmark_names = [
    "NOSE",
    "LEFT_EYE_INNER",
    "LEFT_EYE",
    "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER",
    "RIGHT_EYE",
    "RIGHT_EYE_OUTER",
    "LEFT_EAR",
    "RIGHT_EAR",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_PINKY",
    "RIGHT_PINKY",
    "LEFT_INDEX",
    "RIGHT_INDEX",
    "LEFT_THUMB",
    "RIGHT_THUMB",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX"
]


selected_landmarks = [
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_EAR",
    "RIGHT_EAR"
]


landmark_groups = {

    # Shoulder flare angle
    "left_shoulder": {
        "landmarks": [
            "LEFT_ELBOW",
            "LEFT_SHOULDER",
            "LEFT_HIP"
        ]
    },

    "right_shoulder": {
        "landmarks": [
            "RIGHT_ELBOW",
            "RIGHT_SHOULDER",
            "RIGHT_HIP"
        ]
    },

    # Bodyline angle
    "left_hip": {
        "landmarks": [
            "LEFT_SHOULDER",
            "LEFT_HIP",
            "LEFT_ANKLE"
        ]
    },

    "right_hip": {
        "landmarks": [
            "RIGHT_SHOULDER",
            "RIGHT_HIP",
            "RIGHT_ANKLE"
        ]
    },

    # Wrist width
    "wrist_width": {
        "landmarks": [
            "LEFT_WRIST",
            "RIGHT_WRIST"
        ]
    },

    # Elbow flexion angle
    "right_elbow_flexion": {
        "landmarks": [
            "RIGHT_WRIST",
            "RIGHT_ELBOW",
            "RIGHT_SHOULDER"
        ]
    },

    "left_elbow_flexion": {
        "landmarks": [
            "LEFT_WRIST",
            "LEFT_ELBOW",
            "LEFT_SHOULDER"
        ]
    }
}
