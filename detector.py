import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageSequence
import cv2
import tempfile
import numpy as np
from collections import Counter

# ---------------- CONFIG ----------------

st.set_page_config(page_title="Jewellery AI Detector", layout="wide")
st.title("💎 Jewellery AI Detection Dashboard")

model = YOLO("yolov8n.pt")

# ---------------- SESSION STORAGE ----------------

if "summary" not in st.session_state:
    st.session_state.summary = Counter()

if "unique_ids" not in st.session_state:
    st.session_state.unique_ids = set()

if "stop" not in st.session_state:
    st.session_state.stop = False

# ---------------- CONTROLS ----------------

col1, col2 = st.columns(2)

with col1:
    process = st.button("🚀 Submit & Process")

with col2:
    if st.button("🛑 Stop"):
        st.session_state.stop = True

if st.button("🔄 Reset Dashboard"):
    st.session_state.summary = Counter()
    st.session_state.unique_ids = set()
    st.success("Dashboard cleared")

# ---------------- MODE SELECT ----------------

modes = st.multiselect(
    "Select input type:",
    ["Image Snapshot", "Video / Live Scan"]
)

uploaded_img = None
uploaded_vid = None

if "Image Snapshot" in modes:
    uploaded_img = st.file_uploader(
        "Upload Image",
        type=["jpg", "png", "jpeg"],
        key="img"
    )

if "Video / Live Scan" in modes:
    uploaded_vid = st.file_uploader(
        "Upload Video / GIF",
        type=["mp4", "avi", "mov", "gif"],
        key="vid"
    )

# ======================================================
# IMAGE PROCESSING
# ======================================================

def process_image(uploaded):

    counter = Counter()

    image = Image.open(uploaded)
    results = model(image, conf=0.4)

    annotated = results[0].plot()
    st.image(annotated, caption="Detected Image")

    if results[0].boxes:

        classes = results[0].boxes.cls.tolist()
        names = model.names

        for c in classes:
            counter[names[int(c)]] += 1

    return counter


# ======================================================
# GIF PROCESSING
# ======================================================

def process_gif(uploaded):

    counter = Counter()
    unique_ids = set()

    gif = Image.open(uploaded)

    frame_window = st.empty()

    for i, frame in enumerate(ImageSequence.Iterator(gif)):

        if st.session_state.stop:
            break

        # skip frames for performance
        if i % 3 != 0:
            continue

        frame = np.array(frame.convert("RGB"))
        frame = cv2.resize(frame, (640, 480))

        results = model.track(frame, persist=True, conf=0.4)

        annotated = results[0].plot()
        frame_window.image(annotated, channels="BGR")

        boxes = results[0].boxes

        if boxes and boxes.id is not None:

            ids = boxes.id.tolist()
            classes = boxes.cls.tolist()
            names = model.names

            for obj_id, cls in zip(ids, classes):

                if obj_id not in unique_ids:
                    unique_ids.add(obj_id)
                    counter[names[int(cls)]] += 1

    return counter, unique_ids


# ======================================================
# VIDEO PROCESSING
# ======================================================

def process_video(uploaded):

    counter = Counter()
    unique_ids = set()

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded.read())

    cap = cv2.VideoCapture(tfile.name)
    frame_window = st.empty()

    frame_count = 0

    while cap.isOpened():

        if st.session_state.stop:
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # skip frames for speed
        if frame_count % 3 != 0:
            continue

        frame = cv2.resize(frame, (640, 480))

        results = model.track(frame, persist=True, conf=0.4)

        annotated = results[0].plot()
        frame_window.image(annotated, channels="BGR")

        boxes = results[0].boxes

        if boxes and boxes.id is not None:

            ids = boxes.id.tolist()
            classes = boxes.cls.tolist()
            names = model.names

            for obj_id, cls in zip(ids, classes):

                if obj_id not in unique_ids:
                    unique_ids.add(obj_id)
                    counter[names[int(cls)]] += 1

    cap.release()

    return counter, unique_ids


# ======================================================
# PROCESS PIPELINE
# ======================================================

if process:

    st.session_state.stop = False

    # -------- IMAGE --------

    if uploaded_img:

        st.subheader("🖼 Processing Image")
        img_result = process_image(uploaded_img)
        st.session_state.summary.update(img_result)

    # -------- VIDEO / GIF --------

    if uploaded_vid:

        st.subheader("🎥 Processing Video/GIF")

        if uploaded_vid.type == "image/gif":

            vid_result, ids = process_gif(uploaded_vid)

        else:

            vid_result, ids = process_video(uploaded_vid)

        st.session_state.summary.update(vid_result)
        st.session_state.unique_ids.update(ids)

    st.success("✅ Processing complete")


# ======================================================
# DASHBOARD
# ======================================================

st.sidebar.title("📊 Inventory Dashboard")

if st.session_state.summary:

    for obj, qty in st.session_state.summary.items():
        st.sidebar.write(f"{obj} → {qty}")

    if st.session_state.unique_ids:
        st.sidebar.write("---")
        st.sidebar.write(
            f"👥 Unique tracked → {len(st.session_state.unique_ids)}"
        )

else:
    st.sidebar.write("No detections yet.")
