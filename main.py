import cv2
import mediapipe as mp
import numpy as np

# Mediapipe çözümleri
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

normal_img = cv2.imread('src/monkey-normal.jpg')
think_img = cv2.imread('src/monkey-thinking.jpg')
knowing_img = cv2.imread('src/monkey-knowing.jpg')

current_img = normal_img

cv2.namedWindow("Maymun Ekrani", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Maymun Ekrani", 600, 600)

cv2.namedWindow("Kamera Ekrani", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Kamera Ekrani", 600, 600)

def get_finger_status(hand_landmarks):
    
    tip_ids = [4, 8, 12, 16, 20]
    fingers = []
    lm = hand_landmarks.landmark

    # Thumb (compare x coordinate)
    fingers.append(1 if lm[tip_ids[0]].x < lm[tip_ids[0] - 1].x else 0)

    # Other fingers (compare y coordinates)
    for i in range(1, 5):
        fingers.append(1 if lm[tip_ids[i]].y < lm[tip_ids[i] - 2].y else 0)

    return fingers


def get_index_tip(hand_landmarks, frame_shape):
    h, w, _ = frame_shape
    landmark = hand_landmarks.landmark[8]  # İşaret parmağı ucu
    return int(landmark.x * w), int(landmark.y * h)

with(
    mp_hands.Hands(
        max_num_hands=1,
          min_detection_confidence=0.7
    ) as hands,
    mp_face.FaceDetection(
        min_detection_confidence=0.7
    ) as face_detection
):
    while cap.isOpened():
        ret, frame = cap.read()

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hand_result = hands.process(rgb_frame)
        face_result = face_detection.process(rgb_frame)

        if hand_result.multi_hand_landmarks:
            for hand_landmarks in hand_result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

                fingers = get_finger_status(hand_landmarks)

                only_isaret_up = fingers == [0, 1, 0, 0, 0]
                only_orta_up = fingers == [0, 0, 1, 0, 0]
                only_yuzuk_up = fingers == [0, 0, 0, 1, 0]

                index_x, index_y = get_index_tip(hand_landmarks, frame.shape)

                near_head = False
                if face_result.detections:
                    detection = face_result.detections[0]
                    box = detection.location_data.relative_bounding_box
                    h, w, _ = frame.shape

                    face_center_x = int((box.xmin + box.width / 2) * w)
                    face_center_y = int((box.ymin + box.height / 2) * h)

                    distance = np.hypot(index_x - face_center_x, index_y - face_center_y)

                    near_head = distance < 100

                    cv2.rectangle(frame, (face_center_x - 5, face_center_y - 5), (face_center_x + 5, face_center_y + 5), (255, 0, 0), 2)
                    cv2.circle(frame, (index_x, index_y), 8, (0, 255, 0), -1)

                if only_isaret_up or only_orta_up or only_yuzuk_up:
                    current_img = knowing_img
                elif near_head:
                    current_img = think_img
                else:
                    current_img = normal_img

        # Programi baslat
        if not ret:
            print("Kameradan görüntü alınamıyor.")
            break

        cv2.imshow("Kamera Ekrani", frame)
        cv2.imshow("Maymun Ekrani", current_img)

        if cv2.waitKey(1) & 0xFF == 27: # esc tusuna basinca cik
            break 