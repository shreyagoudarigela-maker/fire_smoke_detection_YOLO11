
import streamlit as st
import cv2
import av
import tempfile
import os
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

st.set_page_config(
    page_title="Fire and Smoke Detection",
    page_icon="🔥",
    layout="wide"
)



# ---------------------------------
# PROFESSIONAL GRADIENT THEME
# ---------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #0F172A 0%,
        #241238 50%,
        #3B1728 100%
    );
    color: #F8FAFC;
}

/* Main content width */
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* General text */
p, label, .stMarkdown {
    color: #E2E8F0;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #252044,
        #3B254A
    );
    border: 1px solid #6D426B;
    border-radius: 14px;
    padding: 18px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #F97316,
        #EF4444
    );
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #EA580C,
        #DC2626
    );
    color: white;
    border: none;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #E2E8F0;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #FB923C !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(45, 35, 75, 0.8);
    border: 1px solid #6D426B;
    border-radius: 12px;
    padding: 12px;
}

/* Dividers */
hr {
    border-color: #6D426B;
}

/* Alerts */
.stAlert {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)



st.title("🔥 Fire and Smoke Detection")
st.write("Real-Time Fire and Smoke Detection using YOLO11")

@st.cache_resource
def load_model():
    return YOLO("model/best.pt")

model = load_model()

st.success("Trained YOLO11 model loaded successfully!")

tab1, tab2, tab3, tab4 = st.tabs([
    "📷 Live Webcam",
    "🎥 Test Video",
    "📊 Analytics",
    "ℹ️ About Project"
])
# ---------------------------------
# TAB 1: LIVE WEBCAM
# ---------------------------------
with tab1:

    st.subheader("Live Camera Detection")
    st.write("Click START to activate your webcam.")

    class FireSmokeDetector(VideoProcessorBase):

        def recv(self, frame):

            img = frame.to_ndarray(format="bgr24")

            results = model.predict(
    source=frame,
    imgsz=640,
    conf=0.10,
    verbose=False
)

            annotated_img = results[0].plot()

            return av.VideoFrame.from_ndarray(
                annotated_img,
                format="bgr24"
            )

    webrtc_streamer(
        key="fire-smoke-detection",
        video_processor_factory=FireSmokeDetector,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

# ---------------------------------
# TAB 2: VIDEO FILE DETECTION
# ---------------------------------
with tab2:

    st.subheader("Fire and Smoke Detection from Video")

    uploaded_video = st.file_uploader(
        "Upload a Fire or Smoke video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.05,
        max_value=0.90,
        value=0.15,
        step=0.05
    )

    if uploaded_video is not None:

        if st.button("🚀 Start Video Detection"):

            progress = st.progress(0)
            status = st.empty()

            input_path = None
            output_path = None

            try:

                # Save uploaded video temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_input:

                    temp_input.write(uploaded_video.getvalue())
                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if fps <= 0:
                    fps = 25

                if total_frames <= 0:
                    st.error("Unable to read this video.")
                    cap.release()
                    st.stop()

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                # Create output video
                output_path = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ).name

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height)
                )

                frame_count = 0

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    results = model.predict(
                        source=frame,
                        imgsz=416,
                        conf=confidence,
                        verbose=False
                    )

                    annotated_frame = results[0].plot()

                    writer.write(annotated_frame)

                    frame_count += 1

                    progress.progress(
                        min(frame_count / total_frames, 1.0)
                    )

                    status.write(
                        f"Processing frame {frame_count} "
                        f"of {total_frames}"
                    )

                cap.release()
                writer.release()

                progress.progress(1.0)
                status.success("Video detection completed! 🎉")

                # Display output video
                st.subheader("🎯 Detection Result")

                with open(output_path, "rb") as video_file:
                    st.video(video_file.read())

                st.download_button(
                    label="⬇️ Download Detected Video",
                    data=open(output_path, "rb").read(),
                    file_name="fire_smoke_detection.mp4",
                    mime="video/mp4"
                )

            except Exception as e:

                st.error(f"Video processing error: {e}")

            finally:

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)


# ---------------------------------
# TAB 3: ANALYTICS DASHBOARD
# ---------------------------------
with tab3:

    st.header("📊 Model Performance Analytics")

    st.subheader("Overall Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Precision", "70.46%")
    col2.metric("Recall", "57.74%")
    col3.metric("mAP50", "65.23%")
    col4.metric("mAP50-95", "35.88%")

    st.divider()

    st.subheader("Class-wise Performance")

    import pandas as pd

    performance_data = pd.DataFrame({
        "Class": ["Fire", "Smoke"],
        "Precision": [76.15, 64.77],
        "Recall": [72.02, 43.45],
        "mAP50": [78.17, 52.30],
        "mAP50-95": [45.59, 26.18]
    })

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Performance Comparison")

    chart_data = performance_data.set_index("Class")

    st.bar_chart(chart_data)

    st.info(
        "The model currently performs better on Fire detection "
        "than Smoke detection. Thin smoke and smaller objects "
        "can be challenging to detect."
    )

# ---------------------------------
# TAB 4: ABOUT THE PROJECT
# ---------------------------------
with tab4:

    st.header("ℹ️ About the Project")

    st.subheader("🔥 Fire and Smoke Detection using YOLO11")

    st.write("""
    This project is a computer vision-based object detection
    system developed using a custom-trained YOLO11 model.

    It identifies Fire and Smoke in images and videos using
    bounding boxes and confidence scores.
    """)

    st.divider()

    st.subheader("🎯 Project Objectives")

    st.markdown("""
    - Detect fire and smoke automatically.
    - Identify objects using bounding boxes.
    - Display prediction confidence scores.
    - Support uploaded video detection.
    - Enable live webcam detection.
    """)

    st.divider()

    st.subheader("🛠️ Technologies Used")

    st.markdown("""
    - **Python** – Programming language
    - **YOLO11** – Object detection model
    - **OpenCV** – Video and image processing
    - **Roboflow** – Dataset and annotations
    - **Streamlit** – Web application interface
    - **Streamlit-WebRTC** – Live webcam streaming
    """)

    st.divider()

    st.subheader("🧠 Model Information")

    st.write("Model: YOLO11n")
    st.write("Training Epochs: 30")
    st.write("Image Size: 640")
    st.write("Classes: Fire and Smoke")

    st.divider()

    st.subheader("📊 Model Performance")

    st.write("""
    The model was evaluated using Precision, Recall,
    mAP50 and mAP50-95.

    It achieved better detection performance for Fire
    compared to Smoke. Smaller flames and thin smoke
    can be challenging to detect.
    """)

    st.divider()

    st.subheader("⚠️ Limitations")

    st.write("""
    This application is an educational computer vision
    project. It may miss small flames or thin smoke and
    should not be used as a replacement for certified
    fire alarm or safety systems.
    """)

    st.divider()

    st.caption("Developed as a Machine Learning and Computer Vision project.")
