import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
from urllib.request import urlretrieve


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path("models/hand_landmarker.task")

# Connections for the 21 hand landmarks.
HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]


def ensure_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def to_pixel(point, width: int, height: int) -> tuple[int, int]:
    x = max(0, min(width - 1, int(point.x * width)))
    y = max(0, min(height - 1, int(point.y * height)))
    return x, y


def draw_hand(frame, hand_landmarks) -> None:
    h, w, _ = frame.shape

    for start_idx, end_idx in HAND_CONNECTIONS:
        start = to_pixel(hand_landmarks[start_idx], w, h)
        end = to_pixel(hand_landmarks[end_idx], w, h)
        cv2.line(frame, start, end, (60, 180, 255), 2)

    for landmark in hand_landmarks:
        x, y = to_pixel(landmark, w, h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


def main():
    model_path = ensure_model()

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=vision.RunningMode.VIDEO,
    )
    hand_landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Nao foi possivel acessar a webcam (indice 0).")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            for i, hand_landmarks in enumerate(result.hand_landmarks):
                draw_hand(frame, hand_landmarks)

                # Landmark 8 = ponta do dedo indicador.
                h, w, _ = frame.shape
                x, y = to_pixel(hand_landmarks[8], w, h)
                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

                label = "Desconhecida"
                score = 0.0
                if i < len(result.handedness) and result.handedness[i]:
                    category = result.handedness[i][0]
                    # imagem espelhada
                    label_map = {
                        "Left": "Direita",
                        "Right": "Esquerda",
                    }
                    label = label_map.get(
                        category.category_name, category.category_name
                    )
                    score = category.score

                cv2.putText(
                    frame,
                    f"{label} ({score:.2f}) | Indicador: ({x}, {y})",
                    (0, (i + 1) * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )

        cv2.putText(
            frame,
            "Pressione Q para sair",
            (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Hand Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    hand_landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
