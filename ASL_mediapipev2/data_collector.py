import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import cv2
import mediapipe as mp
import numpy as np
import os
import csv

# --- CONFIG ---
DOSYA_ADI = 'isaret_dili_verisi.csv'
HARF = 'Y' # change per run to collect different letters
ORNEK_SAYISI = 250 # how many samples per run
# ---------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# create file and header if not exists
if not os.path.exists(DOSYA_ADI):
    with open(DOSYA_ADI, mode='w', newline='') as f:
        writer = csv.writer(f)
        basliklar = ['label']
        for i in range(21):
            basliklar.append(f'x{i}')
            basliklar.append(f'y{i}')
        writer.writerow(basliklar)

def normalize_landmarks(coords):
    coords = np.array(coords).reshape(21, 2)
    wrist = coords[0]
    coords = coords - wrist
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords = coords / max_dist
    return coords.flatten()

cap = cv2.VideoCapture(0)
print(f"'{HARF}' harfi için veri toplanacak. Hazır olunca 's' tuşuna bas.")

sayac = 0
kayit_modu = False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            koordinatlar = []
        for lm in hand_landmarks.landmark:
            koordinatlar.append(lm.x)
            koordinatlar.append(lm.y)


        if kayit_modu and sayac < ORNEK_SAYISI:
            norm = normalize_landmarks(koordinatlar)
            with open(DOSYA_ADI, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([HARF] + list(norm))
            sayac += 1
            cv2.putText(frame, f"KAYDEDILIYOR: {sayac}/{ORNEK_SAYISI}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    if sayac >= ORNEK_SAYISI:
        kayit_modu = False
        cv2.putText(frame, f"TAMAMLANDI ({HARF})", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow('Veri Toplayici (Landmarks)', frame)
    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    if key == ord('s'):
        sayac = 0
        kayit_modu = True
        print('Kayıt başladı...')


cap.release()
cv2.destroyAllWindows()