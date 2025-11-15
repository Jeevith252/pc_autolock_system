import cv2
import ctypes
import threading
import os
import time


class FaceLockEngine:
    def __init__(self):
        BASE = os.getcwd()
        self.cascade_path = os.path.join(BASE, "haarcascade_frontalface_default.xml")
        self.trainer_path = os.path.join(BASE, "trainer", "trainer.yml")

        self.status = "Stopped"     # Running / Unknown / Unlocked / No Face / Stopped
        self.running = False

        # Load models
        self.faceCascade = cv2.CascadeClassifier(self.cascade_path)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

        if os.path.exists(self.trainer_path):
            self.recognizer.read(self.trainer_path)

    # Start background recognition thread
    def start(self):
        if not os.path.exists(self.trainer_path):
            self.status = "Trainer file missing"
            return False

        if self.running:
            return True

        self.running = True
        self.status = "Running"

        threading.Thread(target=self._run_engine, daemon=True).start()
        return True

    # Stop face recognition
    def stop(self):
        self.running = False
        self.status = "Stopped"

    # Background loop
    def _run_engine(self):
        cam = cv2.VideoCapture(0)

        while self.running:
            ret, img = cam.read()
            if not ret:
                self.status = "Camera Error"
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.faceCascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) == 0:
                self.status = "No Face"
                time.sleep(0.3)
                continue

            for (x, y, w, h) in faces:
                Id, conf = self.recognizer.predict(gray[y:y+h, x:x+w])

                if conf > 70:
                    self.status = "Unknown"
                    ctypes.windll.user32.LockWorkStation()
                    time.sleep(3)
                else:
                    self.status = "Unlocked"

            time.sleep(0.4)

        cam.release()
