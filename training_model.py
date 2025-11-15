import cv2
import numpy as np
import os

dataset_path = os.path.join(os.getcwd(), "dataset")
trainer_path = os.path.join(os.getcwd(), "trainer")

if not os.path.exists(trainer_path):
    os.makedirs(trainer_path)

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []

    for image_path in image_paths:
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        id = int(os.path.split(image_path)[-1].split(".")[1])
        face_samples.append(gray)
        ids.append(id)

    return face_samples, ids

faces, ids = get_images_and_labels(dataset_path)

recognizer.train(faces, np.array(ids))
recognizer.write(os.path.join(trainer_path, "trainer.yml"))

print("Training complete. Model saved in trainer/trainer.yml")
