
# import streamlit as st
# from pathlib import Path
# from streamlit_webrtc import webrtc_streamer
# import av
# import subprocess
# import time
# import cv2
# import tempfile

# from streamlit_webrtc import VideoProcessorBase
# from mediapipe.tasks.python import vision

# from config import options
# from processor import process_frame, initialize_state
# from processor import process_video
# from viz.graphs import (
#     plot_position_graph,
#     plot_speed_graph
# )

# import matplotlib.pyplot as plt


# # Page configuration
# st.set_page_config(
#     page_title="Push-up Form Analyzer",
#     page_icon="🏋️",
#     layout="wide"
# )

# st.title("🏋️ Push-up Form Analyzer")
# st.write("Analyze your push-up technique using computer vision.")

# st.divider()

# st.header("Live Webcam Analysis")

# class WebcamProcessor(VideoProcessorBase):

#     def __init__(self):
#         self.state = initialize_state()
#         self.landmarker = vision.PoseLandmarker.create_from_options(options)

#     def recv(self, frame):

#         img = frame.to_ndarray(format="bgr24")

#         timestamp_ms = time.monotonic_ns() // 1_000_000

#         annotated_frame = process_frame(
#             img,
#             self.landmarker,
#             timestamp_ms,
#             self.state
#         )

#         return av.VideoFrame.from_ndarray(
#             annotated_frame,
#             format="bgr24"
#         )

# webrtc_streamer(
#     key="pushup-webcam",
#     video_processor_factory=WebcamProcessor,
#     media_stream_constraints={
#         "video": True,
#         "audio": False
#     },
#     async_processing=True
# )

# # Video selection
# VIDEO_DIR = Path("videos")
# OUTPUT_DIR = Path("output")

# OUTPUT_DIR.mkdir(exist_ok=True)

# demo_videos = list(VIDEO_DIR.glob("*.mp4"))

# if not demo_videos:
#     st.warning("No demo videos found in the videos folder.")

# else:

#     selected_video = st.selectbox(
#         "Choose a demo video",
#         demo_videos,
#         format_func=lambda path: path.name
#     )

#     uploaded_video = st.file_uploader(
#         "Or upload your own video",
#         type=["mp4", "mov", "avi"]
#     )

#     if st.button("Analyze Video"):

#         output_path = OUTPUT_DIR / "processed.mp4"

#         with st.spinner("Analyzing your push-up form..."):

#             results = process_video(
#                 input_path=str(selected_video),
#                 output_path=str(output_path)
#             )
#             browser_video = OUTPUT_DIR / "processed_h264.mp4"

#             subprocess.run(
#                 [
#                     "ffmpeg",
#                     "-y",
#                     "-i", str(output_path),
#                     "-vcodec", "libx264",
#                     "-pix_fmt", "yuv420p",
#                     "-acodec", "aac",
#                     str(browser_video)
#                 ],
#                 check=True
#             )

#         st.success("Analysis complete!")

#         # Display processed video
#         st.subheader("Processed Video")

#         st.video(str(browser_video))

#         # Display graphs
#         st.subheader("Movement Analysis")

#         col1, col2 = st.columns(2)

#         with col1:
#             fig, ax = plt.subplots(figsize=(8, 4))
#             plot_position_graph(
#                 results["timestamps"],
#                 results["shoulder_y_values"],
#                 results["hip_y_values"]
#             )
#             st.pyplot(plt.gcf())
#             plt.close()

#         with col2:
#             fig, ax = plt.subplots(figsize=(8, 4))
#             plot_speed_graph(
#                 results["speed_timestamps"],
#                 results["shoulder_speed_list"],
#                 results["hip_speed_list"]
#             )
#             st.pyplot(plt.gcf())
#             plt.close()



import streamlit as st
import subprocess
import tempfile
import time
import cv2
import av
import matplotlib.pyplot as plt

from pathlib import Path

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

from mediapipe.tasks.python import vision

from config import options
from processor import (
    process_video,
    process_frame,
    initialize_state
)

from viz.graphs import (
    plot_position_graph,
    plot_speed_graph
)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Push-up Form Analyzer",
    page_icon="🏋️",
    layout="wide"
)

st.title("🏋️ Push-up Form Analyzer")

st.write(
    "Analyze your push-up technique using computer vision."
)


# --------------------------------------------------
# Directories
# --------------------------------------------------

VIDEO_DIR = Path("videos")
OUTPUT_DIR = Path("output")

OUTPUT_DIR.mkdir(exist_ok=True)

demo_videos = list(VIDEO_DIR.glob("*.mp4"))


# --------------------------------------------------
# Webcam Processor
# --------------------------------------------------

class WebcamProcessor(VideoProcessorBase):

    def __init__(self):

        self.state = initialize_state()

        self.landmarker = (
            vision.PoseLandmarker.create_from_options(options)
        )

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        timestamp_ms = time.monotonic_ns() // 1_000_000

        annotated_frame = process_frame(
            img,
            self.landmarker,
            timestamp_ms,
            self.state
        )

        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )


# --------------------------------------------------
# Live Webcam Analysis
# --------------------------------------------------

st.divider()

st.header("Live Webcam Analysis")

st.write(
    "Start your webcam to see real-time pose detection "
    "and push-up form assessment."
)

webrtc_streamer(
    key="pushup-webcam",
    video_processor_factory=WebcamProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True,
    video_html_attrs={
        "style": {
            "width": "100%",
            "maxWidth": "100%",
            "height": "auto",
            "display": "block"
        },
        "controls": False,
        "autoPlay": True
    }
)
# --------------------------------------------------
# Video Analysis
# --------------------------------------------------

st.header("Video Analysis")

# Demo video selection

if demo_videos:

    selected_video = st.selectbox(
        "Choose a demo video",
        demo_videos,
        format_func=lambda path: path.name
    )

else:

    selected_video = None

    st.info("No demo videos found in the videos folder.")


# Upload video

uploaded_video = st.file_uploader(
    "Or upload your own video",
    type=["mp4", "mov", "avi"]
)


# Analyze button

if st.button("Analyze Video"):

    if uploaded_video is None and selected_video is None:

        st.warning("Please select a demo video or upload a video.")

    else:

        output_path = OUTPUT_DIR / "processed.mp4"

        # Choose input video

        temp_path = None

        if uploaded_video is not None:

            with tempfile.NamedTemporaryFile(
                suffix=Path(uploaded_video.name).suffix,
                delete=False
            ) as temp_file:

                temp_file.write(uploaded_video.getvalue())

                input_path = temp_file.name
                temp_path = input_path

        else:

            input_path = str(selected_video)


        try:

            with st.spinner("Analyzing your push-up form..."):

                # Process video

                results = process_video(
                    input_path=input_path,
                    output_path=str(output_path)
                )

                # Convert video to browser-compatible format

                browser_video = OUTPUT_DIR / "processed_h264.mp4"

                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i", str(output_path),
                        "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p",
                        "-acodec", "aac",
                        str(browser_video)
                    ],
                    check=True,
                    capture_output=True,
                    text=True
                )

            st.success("Analysis complete!")

            # Display processed video

            st.subheader("Processed Video")

            st.video(str(browser_video))


            # Display graphs

            st.subheader("Movement Analysis")

            col1, col2 = st.columns(2)

            with col1:

                plot_position_graph(
                    results["timestamps"],
                    results["shoulder_y_values"],
                    results["hip_y_values"]
                )

                st.pyplot(plt.gcf())

                plt.close()


            with col2:

                plot_speed_graph(
                    results["speed_timestamps"],
                    results["shoulder_speed_list"],
                    results["hip_speed_list"]
                )

                st.pyplot(plt.gcf())

                plt.close()


        finally:

            # Remove temporary uploaded video

            if temp_path and Path(temp_path).exists():

                Path(temp_path).unlink()


