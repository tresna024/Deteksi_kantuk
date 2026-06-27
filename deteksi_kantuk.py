# import paket-paket yang diperlukan
import time
import argparse
import imutils
import cv2
import dlib
from imutils.video import VideoStream
from imutils import face_utils
from scipy.spatial import distance as dist
from gpiozero import Buzzer

def aspek_rasio_mata(mata):
    A = dist.euclidean(mata[1], mata[5])
    B = dist.euclidean(mata[2], mata[4])
    C = dist.euclidean(mata[0], mata[3])
    arm = (A + B) / (2.0 * C)
    return arm

def final_arm(bentuk):
    (KRmulai, KRakhir) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (KNNmulai, KNNakhir) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    Matakiri = bentuk[KRmulai:KRakhir]
    Matakanan = bentuk[KNNmulai:KNNakhir]
    Kiriarm = aspek_rasio_mata(Matakiri)
    Kananarm = aspek_rasio_mata(Matakanan)

    arm = (Kiriarm + Kananarm) / 2.0
    return (arm, Matakiri, Matakanan)

def aspek_rasio_mulut(mulut):
    A = dist.euclidean(mulut[2], mulut[10])
    B = dist.euclidean(mulut[3], mulut[9])
    C = dist.euclidean(mulut[4], mulut[8])
    D = dist.euclidean(mulut[0], mulut[6])
    arb = (A + B + C) / (3 * D)
    return arb

def final_mar(bentuk):
    (Mulutawal, Mulutakhir) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
    Mulut1 = bentuk[Mulutawal:Mulutakhir]
    arb = aspek_rasio_mulut(Mulut1)
    return (arb, Mulut1)

# ── Argumen & inisialisasi model ──────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("-w", "--webcam", type=int, default=0,
                help="index of webcam on system")
args = vars(ap.parse_args())

detector  = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
buzzer    = Buzzer(4)

# ── Parameter deteksi ─────────────────────────────────────────────────────────
MICROSLEEP_THRESHOLD  = 0.20   # EAR di bawah nilai ini → mata tertutup
MENGUAP_THRESHOLD     = 0.50   # MAR di atas nilai ini  → mulut terbuka lebar
EYE_AR_CONSEC_FRAMES  = 1      # frame berturut-turut untuk dihitung 1 kedip

# ── Variabel state ────────────────────────────────────────────────────────────
startTime  = time.time()

# Kedipan per menit
kedip        = 0
totalkedip   = 0
totalkedip2  = 0
total        = 0          # waktu target reset menit

# Microsleep (mata tertutup > 3 detik)
Matadetik  = 0
Matatotal  = 0

# Menguap (mulut terbuka > 4 detik)
Mulutdetik = 0
Muluttotal = 0

# ── Mulai video stream ────────────────────────────────────────────────────────
print("-> Starting Video Stream")
vs = VideoStream(src=args["webcam"]).start()
time.sleep(1.0)   # beri waktu kamera warm-up

while True:
    frame = vs.read()
    if frame is None:
        continue

    frame = imutils.resize(frame, width=300)
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    detik_sekarang = round(time.time() - startTime, 0)

    if len(rects) >= 1:
        for rect in rects:
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)

            # ── Mata ──────────────────────────────────────────────────────────
            mata      = final_arm(shape)
            arm       = mata[0]
            Matakiri  = mata[1]
            Matakanan = mata[2]

            leftEyeHull  = cv2.convexHull(Matakiri)
            rightEyeHull = cv2.convexHull(Matakanan)
            cv2.drawContours(frame, [leftEyeHull],  -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

            # ── Mulut ─────────────────────────────────────────────────────────
            mulut  = final_mar(shape)
            arb    = mulut[0]
            Mulut1 = mulut[1]

            mouthHull = cv2.convexHull(Mulut1)
            cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)

            # ── Hitung kedipan ────────────────────────────────────────────────
            if arm < MICROSLEEP_THRESHOLD:
                kedip += 1
            else:
                if kedip >= EYE_AR_CONSEC_FRAMES:
                    totalkedip += 1
                kedip = 0

            # ── Cek frekuensi kedip per menit (≤ 8 = mata lelah) ─────────────
            if total == 0:
                total = detik_sekarang + 60
            if total == detik_sekarang:
                totalkedip2 = totalkedip
                total       = 0
                totalkedip  = 0
                if totalkedip2 <= 8:
                    cv2.putText(frame, "MATA LELAH!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    print("[PERINGATAN] Mata pengemudi lelah!")
                    buzzer.on()
                    time.sleep(3)
                    buzzer.off()
                totalkedip2 = 0

            # ── Deteksi microsleep (mata tertutup ≥ 3 detik) ─────────────────
            if arm < MICROSLEEP_THRESHOLD:
                Matadetik = detik_sekarang
                if Matatotal == 0:
                    Matatotal = Matadetik + 3
                if Matatotal == Matadetik:
                    cv2.putText(frame, "MICROSLEEP!", (10, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    print("[PERINGATAN] Pengemudi microsleep!")
                    buzzer.on()
                    time.sleep(1)
                    buzzer.off()
                    Matatotal = 0
            else:
                Matatotal = 0

            # ── Deteksi menguap (mulut terbuka ≥ 4 detik) ────────────────────
            if arb > MENGUAP_THRESHOLD:
                Mulutdetik = detik_sekarang
                if Muluttotal == 0:
                    Muluttotal = Mulutdetik + 4
                if Muluttotal == Mulutdetik:
                    cv2.putText(frame, "MENGUAP!", (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    print("[PERINGATAN] Pengemudi menguap / mengantuk!")
                    buzzer.on()
                    time.sleep(3)
                    buzzer.off()
                    Muluttotal = 0
            else:
                Muluttotal = 0

            # ── Info di layar ─────────────────────────────────────────────────
            cv2.putText(frame, "EAR: {:.2f}".format(arm),
                        (220, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.putText(frame, "MAR: {:.2f}".format(arb),
                        (220, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.putText(frame, "Blinks: {}".format(totalkedip),
                        (220, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.imshow("Deteksi Kantuk", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cv2.destroyAllWindows()
vs.stop()