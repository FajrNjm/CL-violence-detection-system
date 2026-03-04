import cv2
import streamlit as st
import os
import numpy as np
try:
    from tensorflow.keras.models import load_model
except ImportError:
    from keras.models import load_model

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    model_path = "MoBiLSTM_model.h5"
    if os.path.exists(model_path):
        return load_model(model_path)
    return None

model = get_model()

IMG_SIZE = 64
SEQUENCE_LENGTH = 16

# ── Frame saving ──────────────────────────────────────────────────────────────
def save_frame(frame, frame_count):
    if not os.path.exists("frames"):
        os.makedirs("frames")
    filename = os.path.join("frames", f"frame_{frame_count:03d}.jpg")
    cv2.imwrite(filename, frame)

# ── Violence prediction ───────────────────────────────────────────────────────
def predict_violence(frames_buffer):
    if model is None or len(frames_buffer) < SEQUENCE_LENGTH:
        return False, 0.0
    sequence = np.array(frames_buffer[-SEQUENCE_LENGTH:])
    sequence = sequence / 255.0
    sequence = np.expand_dims(sequence, axis=0)
    prediction = model.predict(sequence, verbose=0)
    confidence = float(prediction[0][0])
    return confidence > 0.5, confidence

# ── Session state ─────────────────────────────────────────────────────────────
if "frame_count"   not in st.session_state: st.session_state.frame_count   = 0
if "capture"       not in st.session_state: st.session_state.capture       = False
if "frames_buffer" not in st.session_state: st.session_state.frames_buffer = []
if "violence_count" not in st.session_state: st.session_state.violence_count = 0

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🔴 Violence Detection System")
st.caption("Real-time detection using MoBiLSTM model")

if model:
    st.success("✅ Model loaded successfully!")
else:
    st.warning("⚠️ Model not found — running in capture-only mode")

# Stats row
col_a, col_b, col_c = st.columns(3)
stat_frames   = col_a.metric("Total Frames",    st.session_state.frame_count)
stat_violence = col_b.metric("Violence Events", st.session_state.violence_count)
stat_status   = col_c.empty()

message_placeholder = st.empty()
video_container     = st.empty()
alert_placeholder   = st.empty()

# Buttons
col1, col2 = st.columns(2)
with col1:
    if st.button("▶ Start", use_container_width=True):
        st.session_state.capture        = True
        st.session_state.frame_count    = 0
        st.session_state.frames_buffer  = []
        st.session_state.violence_count = 0
        message_placeholder.empty()
        # Try camera 0 first, then 1
        for cam_index in [0, 1, 2]:
            cap = cv2.VideoCapture(cam_index)
            if cap.isOpened():
                st.session_state.cap = cap
                break
        st.rerun()

with col2:
    if st.button("■ Stop", use_container_width=True):
        st.session_state.capture = False
        if hasattr(st.session_state, "cap"):
            st.session_state.cap.release()
        message_placeholder.success("✅ Video capturing has been stopped.")

# ── Capture loop ──────────────────────────────────────────────────────────────
if st.session_state.capture:
    while st.session_state.capture:
        ret, frame = st.session_state.cap.read()
        if not ret:
            message_placeholder.error("❌ Failed to capture video. Check your camera.")
            st.session_state.capture = False
            if hasattr(st.session_state, "cap"):
                st.session_state.cap.release()
            break

        # Preprocess for model
        resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        st.session_state.frames_buffer.append(resized)

        # Predict every 16 frames
        is_violence, confidence = predict_violence(st.session_state.frames_buffer)

        # Display frame with overlay
        display_frame = frame.copy()
        if is_violence:
            st.session_state.violence_count += 1
            label = f"⚠ VIOLENCE! {confidence:.1%}"
            color = (0, 0, 255)
            cv2.rectangle(display_frame, (0,0), (display_frame.shape[1], display_frame.shape[0]), (0,0,255), 6)
            alert_placeholder.error(f"🚨 VIOLENCE DETECTED! Confidence: {confidence:.1%}")
        else:
            label = f"✔ SAFE  {confidence:.1%}" if model else "📷 Capturing..."
            color = (0, 200, 0)
            alert_placeholder.empty()

        cv2.putText(display_frame, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Show frame
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        video_container.image(frame_rgb, channels="RGB", width=700)

        # Save frame
        save_frame(frame, st.session_state.frame_count)
        st.session_state.frame_count += 1
