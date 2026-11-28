import math

def calculate_distance(point1, point2):
    x1, y1 = point1
    x2, y2 = point2

    distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    return distance


def get_angle_if_visible(pose, landmark_names, points, w, h,
                         visibility_threshold=0.2):

    landmarks = []

    for name in points:
        idx = landmark_names.index(name)
        landmark = pose[idx]

        if landmark.visibility <= visibility_threshold:
            return None

        landmarks.append(landmark)

    coordinates = [
        [int(lm.x * w), int(lm.y * h)]
        for lm in landmarks
    ]

    return calculate_angle(*coordinates)


def get_distance_if_visible(pose, landmark_names, points, w, h,
                             visibility_threshold=0.2):

    landmarks = []

    for name in points:
        idx = landmark_names.index(name)
        landmark = pose[idx]

        if landmark.visibility <= visibility_threshold:
            return None

        landmarks.append(landmark)

    coordinates = [
        [int(lm.x * w), int(lm.y * h)]
        for lm in landmarks
    ]

    return calculate_distance(*coordinates)

import numpy as np

# Each group is named by its center landmark

def calculate_angle(a, b, c):
    a = np.array(a)  # First
    b = np.array(b)  # Mid
    c = np.array(c)  # End

    radians = (
        np.arctan2(c[1] - b[1], c[0] - b[0])
        - np.arctan2(a[1] - b[1], a[0] - b[0])
    )

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


def get_visible_midpoint(pose, landmark_names, point1, point2, w, h):

    idx1 = landmark_names.index(point1)
    idx2 = landmark_names.index(point2)

    lm1 = pose[idx1]
    lm2 = pose[idx2]

    visible1 = lm1.visibility > 0.4
    visible2 = lm2.visibility > 0.4

    if visible1 and visible2:
        x = int((lm1.x + lm2.x) / 2 * w)
        y = int((lm1.y + lm2.y) / 2 * h)

    elif visible1:
        x = int(lm1.x * w)
        y = int(lm1.y * h)

    elif visible2:
        x = int(lm2.x * w)
        y = int(lm2.y * h)

    else:
        return None

    return (x, y)