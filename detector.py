import streamlit as st
import cv2
import numpy as np
import tempfile
import pandas as pd
from collections import Counter
from ultralytics import YOLO
import time

# ---------------- CONFIG ----------------

st.set_page_config(page_title="ERP YOLOv10 Tracker", layout="wide")
st.title("📦 ERP AI Object Tracking — YOLOv10")

# Session state
if "global_counts" not in st.session_state:
    st.session_state.global_counts = Counter()

# Load YOLOv10 model
@st.cache_resource
def load_model():
    # choose: yolov10n / s / m / l depending on power
    return YOLO("yolov10n.pt")

model = load_model()

# ---------------- UI ----------------

col1, col2 = st.columns(2)

with col1:
    mode = st.radio(
        "Counting Mode:",
        ["Conveyor Mode (count repeats)", "Shelf Mode (unique inventory)"]
    )

with col2:
    if st.button("🔄 Reset Dashboard"):
        st.session_state.global_counts = Counter()
        st.success("Dashboard reset")

FRAME_SKIP = st.slider(
    "Video speed optimization (frame skip)",
    min_value=1,
    max_value=5,
    value=2
)

files = st.file_uploader(
    "Upload images/videos",
    accept_multiple_files=True,
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi"]
)

# ---------------- IMAGE PROCESS ----------------

def process_image(file):

    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), 1)

    results = model.track(
        image,
        persist=True,
        conf=0.4,
        iou=0.5
    )

    counts = Counter()

    if results[0].boxes.id is not None:

        boxes = results[0].boxes
        ids = boxes.id.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        seen = set()

        for obj_id, cls in zip(ids, classes):

            label = model.names[int(cls)]

            if mode.startswith("Shelf"):
                if obj_id not in seen:
                    counts[label] += 1
                    seen.add(obj_id)
            else:
                counts[label] += 1

    st.session_state.global_counts.update(counts)

    annotated = results[0].plot()
    st.image(annotated, channels="BGR", caption=file.name)

    return counts

# ---------------- VIDEO PROCESS ----------------

def process_video(file):

    temp = tempfile.NamedTemporaryFile(delete=False)
    temp.write(file.read())

    cap = cv2.VideoCapture(temp.name)

    frame_area = st.empty()
    progress = st.progress(0)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_no = 0

    unique_tracker = set()
    counts = Counter()

    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        frame_no += 1

        if frame_no % FRAME_SKIP != 0:
            continue

        results = model.track(
            frame,
            persist=True,
            conf=0.4,
            iou=0.5
        )

        if results[0].boxes.id is not None:

            boxes = results[0].boxes
            ids = boxes.id.cpu().numpy()
            classes = boxes.cls.cpu().numpy()

            for obj_id, cls in zip(ids, classes):

                label = model.names[int(cls)]

                if mode.startswith("Shelf"):
                    if obj_id not in unique_tracker:
                        counts[label] += 1
                        unique_tracker.add(obj_id)
                else:
                    counts[label] += 1

        annotated = results[0].plot()
        frame_area.image(annotated, channels="BGR")

        if total_frames > 0:
            progress.progress(min(frame_no / total_frames, 1.0))

    cap.release()

    st.session_state.global_counts.update(counts)

    return counts

# ---------------- MAIN LOOP ----------------

if files:

    for file in files:

        st.divider()
        st.subheader(f"Processing: {file.name}")

        start = time.time()

        if file.type.startswith("image"):
            counts = process_image(file)
        else:
            counts = process_video(file)

        st.write("File counts:", dict(counts))
        st.success(f"Completed in {round(time.time() - start, 2)} sec")

# ---------------- DASHBOARD ----------------

st.divider()
st.header("📊 ERP Dashboard")

if st.session_state.global_counts:

    df = pd.DataFrame(
        st.session_state.global_counts.items(),
        columns=["Object", "Total Count"]
    ).sort_values("Total Count", ascending=False)

    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode()

    st.download_button(
        "⬇ Export CSV",
        csv,
        "erp_counts.csv",
        "text/csv"
    )

else:
    st.info("Upload files to start tracking.")
