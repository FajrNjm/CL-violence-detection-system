import cv2
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model  # type: ignore

IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
SEQUENCE_LENGTH = 16

MoBiLSTM_model = load_model("MoBiLSTM_model.h5")


def preprocess_frame(frame):
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    resized = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
    return resized.astype("float32") / 255.0


def predict_stream(source=0, sequence_length=SEQUENCE_LENGTH, predict_every=1):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    window = deque(maxlen=sequence_length)
    prob_hist = deque(maxlen=8)  # متوسط أطول شوي

    frame_count = 0

    # hysteresis thresholds
    ON_THRESH = 0.92    # لازم يكون عالي عشان يدخل Violence
    OFF_THRESH = 0.55   # أقل عشان يطلع من Violence (ما يظل لاصق)

    ON_HITS = 3         # كم مرة متتالية فوق ON_THRESH
    OFF_HITS = 6        # كم مرة متتالية تحت OFF_THRESH

    on_cnt = 0
    off_cnt = 0
    state = "NonViolence"
    last_conf = 0.0

    while True:
        success, frame = cap.read()
        if not success:
            break

        window.append(preprocess_frame(frame))

        if len(window) == sequence_length and (frame_count % predict_every == 0):
            x = np.expand_dims(np.array(window, dtype=np.float32), axis=0)
            probs = MoBiLSTM_model.predict(x, verbose=0)[0]

            viol_prob = float(probs[1])          # احتمال Violence
            prob_hist.append(viol_prob)
            avg_viol = sum(prob_hist) / len(prob_hist)
            last_conf = avg_viol

            if state == "NonViolence":
                # ندخل Violence فقط إذا استمر فوق ON_THRESH
                if avg_viol >= ON_THRESH:
                    on_cnt += 1
                else:
                    on_cnt = 0

                if on_cnt >= ON_HITS:
                    state = "Violence"
                    off_cnt = 0  # reset
            else:
                # نطلع من Violence فقط إذا استمر تحت OFF_THRESH
                if avg_viol <= OFF_THRESH:
                    off_cnt += 1
                else:
                    off_cnt = 0

                if off_cnt >= OFF_HITS:
                    state = "NonViolence"
                    on_cnt = 0  # reset

        # عرض
        color = (0, 0, 255) if state == "Violence" else (0, 255, 0)
        text = f"{state} | viol_avg={last_conf:.3f}"
        cv2.putText(frame, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Real-time Violence Detection", frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    predict_stream(source=0, predict_every=1)