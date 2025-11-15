import cv2
import sys
import ctypes
import os

def assure_path_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Paths
BASE_DIR = os.getcwd()
TRAINER_FILE = os.path.join(BASE_DIR, "trainer", "trainer.yml")
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")

# Ensure trainer folder exists
assure_path_exists(os.path.join(BASE_DIR, "trainer"))

# Recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

if not os.path.exists(TRAINER_FILE):
    print("❌ trainer.yml missing. Run training_model.py first.")
    sys.exit()

recognizer.read(TRAINER_FILE)

# Cascade
if not os.path.exists(CASCADE_PATH):
    print("❌ haarcascade_frontalface_default.xml missing!")
    sys.exit()

faceCascade = cv2.CascadeClassifier(CASCADE_PATH)

font = cv2.FONT_HERSHEY_COMPLEX_SMALL
cam = cv2.VideoCapture(0)

print("Running face recognition...")

while True:
    ret, im = cam.read()
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(im, (x, y), (x + w, y + h), (0,255,0), 2)

        Id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence > 70:  # Unknown face
            cv2.putText(im, "Unknown", (x, y-10), font, 1, (0,0,255), 2)
            cam.release()
            cv2.destroyAllWindows()
            ctypes.windll.user32.LockWorkStation()
            sys.exit()

        else:  # Recognized
            cv2.putText(im, f"User ({round(100-confidence,2)}%)",
                        (x, y-10), font, 1, (255,255,255), 2)

    cv2.imshow("Face Recognition", im)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
