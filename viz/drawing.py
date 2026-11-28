import cv2
import numpy as np
import math


def draw_form_visualization(
    frame,
    pose,
    landmark_names,
    landmark_groups,
    left_shoulder_angle, right_shoulder_angle,
    left_hip_angle, right_hip_angle,
    wrist_width,
    shoulder_midpoint, elbow_midpoint,
    left_elbow_flexion_angle, right_elbow_flexion_angle,
    elbow_shoulder_distance,
    ear_shoulder_distance,
    ear_midpoint,
    overall,
    overall_color,
    statuses
):

    h, w, _ = frame.shape

    # Visual theme (BGR)
    landmark_color = (255, 220, 0)       # Cyan
    connection_color = (220, 220, 220)  # Light grey
    angle_colors = {
        "left_shoulder": (255, 180, 0),
        "right_shoulder": (255, 100, 180),
        "left_hip": (0, 220, 120),
        "right_hip": (180, 100, 255),
        "left_elbow_flexion": (0, 200, 255),
        "right_elbow_flexion": (255, 220, 0),
    }
    distance_colors = {
        "elbow_shoulder_distance": (0, 165, 255),  # Orange
        "ear_shoulder_distance": (255, 140, 0)     # Blue
    }
    bad_color = (0, 0, 255)             # Red
    text_color = (240, 240, 240)        # White

    # 1. Draw connections and landmarks
    drawn_landmarks = set()
    drawn_connections = set()

    for group in landmark_groups.values():

        names = group["landmarks"]

        # Draw connections
        for i in range(len(names) - 1):

            start_idx = landmark_names.index(names[i])
            end_idx = landmark_names.index(names[i + 1])

            connection = tuple(sorted((start_idx, end_idx)))

            if connection not in drawn_connections:

                start = pose[start_idx]
                end = pose[end_idx]

                x1, y1 = int(start.x * w), int(start.y * h)
                x2, y2 = int(end.x * w), int(end.y * h)

                cv2.line(
                    frame, (x1, y1), (x2, y2),
                    connection_color, 2, cv2.LINE_AA
                )

                drawn_connections.add(connection)

        # Draw each landmark only once
        for name in names:

            if name not in drawn_landmarks:

                idx = landmark_names.index(name)
                landmark = pose[idx]

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(
                    frame, (x, y), 5,
                    landmark_color, -1, cv2.LINE_AA
                )

                drawn_landmarks.add(name)

    # 2. Helper function to draw angle arcs
    def draw_angle_arc(group_key, value, status_key):

        if value is None:
            return

        names = landmark_groups[group_key]["landmarks"]

        # First point, joint, third point
        p1 = pose[landmark_names.index(names[0])]
        center = pose[landmark_names.index(names[1])]
        p2 = pose[landmark_names.index(names[2])]

        cx, cy = int(center.x * w), int(center.y * h)

        x1, y1 = int(p1.x * w), int(p1.y * h)
        x2, y2 = int(p2.x * w), int(p2.y * h)

        # Calculate directions of the two lines
        angle1 = math.degrees(math.atan2(y1 - cy, x1 - cx))
        angle2 = math.degrees(math.atan2(y2 - cy, x2 - cx))

        # Use the smaller arc between the two lines
        difference = (angle2 - angle1 + 180) % 360 - 180

        # Generate points along the arc
        radius = 23
        arc_points = []

        for i in range(16):

            angle = math.radians(
                angle1 + difference * i / 15
            )

            px = int(cx + radius * math.cos(angle))
            py = int(cy + radius * math.sin(angle))

            arc_points.append([px, py])

        arc_points = np.array(arc_points, dtype=np.int32)

        # Change arc colour if measurement is BAD
        color = (
            bad_color if statuses.get(status_key) == "BAD"
            else angle_colors[group_key]
        )

        cv2.polylines(
            frame, [arc_points], False,
            color, 2, cv2.LINE_AA
        )

        # Display angle value beside the joint
        angle_text = f"{value:.0f} deg"

        cv2.putText(
            frame,
            angle_text,
            (cx + 25, cy - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA
        )

    # 3. Draw angle arcs
    draw_angle_arc("left_shoulder", left_shoulder_angle, "left_shoulder")
    draw_angle_arc("right_shoulder", right_shoulder_angle, "right_shoulder")

    draw_angle_arc("left_hip", left_hip_angle, "left_hip")
    draw_angle_arc("right_hip", right_hip_angle, "right_hip")

    draw_angle_arc(
        "left_elbow_flexion",
        left_elbow_flexion_angle,
        "left_elbow_flexion"
    )

    draw_angle_arc(
        "right_elbow_flexion",
        right_elbow_flexion_angle,
        "right_elbow_flexion"
    )

    # # 4. Draw midpoints
    # # Shoulder to ear
    if shoulder_midpoint is not None and ear_midpoint is not None:

        color = (
            bad_color
            if statuses.get("ear_shoulder_distance") == "BAD"
            else (255, 140, 0)
        )

        cv2.line(
            frame,
            shoulder_midpoint,
            ear_midpoint,
            color,
            1,
            cv2.LINE_AA
        )


    # Shoulder to elbow
    if shoulder_midpoint is not None and elbow_midpoint is not None:

        color = (
            bad_color
            if statuses.get("elbow_shoulder_distance") == "BAD"
            else (0, 165, 255)
        )

        cv2.line(
            frame,
            shoulder_midpoint,
            elbow_midpoint,
            color,
            1,
            cv2.LINE_AA
        )


    # Draw midpoints on top of the lines
    if shoulder_midpoint is not None:
        cv2.circle(frame, shoulder_midpoint, 6, landmark_color, -1)

    if elbow_midpoint is not None:
        cv2.circle(frame, elbow_midpoint, 6, landmark_color, -1)

    if ear_midpoint is not None:
        cv2.circle(frame, ear_midpoint, 6, landmark_color, -1)

    
    # 5. Semi-transparent information panel
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, h - 195),
        (w - 10, h - 10),
        (0, 0, 0),
        -1
    )

    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # 6. Organize measurements into sections

    angle_data = [
        ("Left Shoulder", left_shoulder_angle, "deg", "left_shoulder"),
        ("Right Shoulder", right_shoulder_angle, "deg", "right_shoulder"),
        ("Left Hip", left_hip_angle, "deg", "left_hip"),
        ("Right Hip", right_hip_angle, "deg", "right_hip"),
        ("Left Elbow Flexion", left_elbow_flexion_angle, "deg", "left_elbow_flexion"),
        ("Right Elbow Flexion", right_elbow_flexion_angle, "deg", "right_elbow_flexion")
    ]

    distance_data = [
        ("Wrist Width", wrist_width, "px", None),
        ("Elbow-Shoulder Distance", elbow_shoulder_distance, "px", "elbow_shoulder_distance"),
        ("Ear-Shoulder Distance", ear_shoulder_distance, "px", "ear_shoulder_distance")
    ]

    # 7. Draw section headings
    heading_color = (255, 255, 255)

    cv2.putText(
        frame, "ANGLES",
        (30, h - 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, heading_color, 2, cv2.LINE_AA
    )

    cv2.putText(
        frame, "DISTANCES",
        (w // 2 + 20, h - 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, heading_color, 2, cv2.LINE_AA
    )

    # Vertical separator
    cv2.line(
        frame,
        (w // 2, h - 155),
        (w // 2, h - 20),
        (100, 100, 100),
        1
    )

    # 8. Display measurements
    def draw_measurement_section(data, x, start_y):

        for i, (label, value, unit, color_key) in enumerate(data):

            status_key = label.lower().replace(" ", "_").replace("-", "_")

            display_color = (
                bad_color if statuses.get(status_key) == "BAD"
                else angle_colors[color_key] if color_key in angle_colors
                else distance_colors[color_key] if color_key in distance_colors
                else text_color
            )

            text = (
                f"{label}: {value:.1f} {unit}"
                if value is not None
                else f"{label}: N/A"
            )

            y = start_y + i * 22

            cv2.putText(
                frame,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                display_color,
                1,
                cv2.LINE_AA
            )

    draw_measurement_section(angle_data, 30, h - 140)
    draw_measurement_section(distance_data, w // 2 + 20, h - 140)


    # 8. Display overall form
    cv2.putText(
        frame,
        f"Overall: {overall}",
        (w - 230, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        overall_color,
        2,
        cv2.LINE_AA
    )

    return frame
