def assess_form(left_shoulder_angle, right_shoulder_angle,
                left_hip_angle, right_hip_angle,
                shoulder_width, wrist_width,
                left_elbow_flexion_angle, right_elbow_flexion_angle,
                shoulder_elbow_diff,
                shoulder_ear_diff):

    statuses = {
        "left_shoulder": "N/A",
        "right_shoulder": "N/A",
        "left_hip": "N/A",
        "right_hip": "N/A",
        "wrist_width": "N/A",
        "left_elbow_flexion": "N/A",
        "right_elbow_flexion": "N/A",
        "elbow_shoulder_distance": "N/A",
        "ear_shoulder_distance": "N/A"
    }

    if left_shoulder_angle is not None:
        statuses["left_shoulder"] = (
            "GOOD" if left_shoulder_angle <= 50 else "BAD"
        )

    if right_shoulder_angle is not None:
        statuses["right_shoulder"] = (
            "GOOD" if right_shoulder_angle <= 50 else "BAD"
        )

    if left_hip_angle is not None:
        statuses["left_hip"] = (
            "GOOD" if left_hip_angle >= 160 else "BAD"
        )

    if right_hip_angle is not None:
        statuses["right_hip"] = (
            "GOOD" if right_hip_angle >= 160 else "BAD"
        )

    if wrist_width is not None and shoulder_width is not None:
        if 100 <= (wrist_width - shoulder_width) <= 200:
            statuses["wrist_width"] = "GOOD"
        else:
            statuses["wrist_width"] = "BAD"

    if left_elbow_flexion_angle is not None:
        statuses["left_elbow_flexion"] = (
            "GOOD" if left_elbow_flexion_angle > 68 else "BAD"
        )

    if right_elbow_flexion_angle is not None:
        statuses["right_elbow_flexion"] = (
            "GOOD" if right_elbow_flexion_angle > 68 else "BAD"
        )

    if shoulder_elbow_diff is not None:
        statuses["elbow_shoulder_distance"] = (
            "GOOD" if shoulder_elbow_diff > -50 else "BAD"
        )

    if shoulder_ear_diff is not None:
        statuses["ear_shoulder_distance"] = (
            "GOOD" if shoulder_ear_diff > 10 else "BAD"
        )

    if all(status == "N/A" for status in statuses.values()):
        overall = "INSUFFICIENT DATA"
    elif "BAD" in statuses.values():
        overall = "BAD FORM"
    else:
        overall = "GOOD FORM"

    return overall, statuses