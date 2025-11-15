import cv2
import os

# Create dataset directory
dataset_path = os.path.join(os.getcwd(), "dataset")
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# Haarcascade file
cascade_path = os.path.join(os.getcwd(), "haarcascade_frontalface_default.xml")
face_detector = cv2.CascadeClassifier(cascade_path)

cam = cv2.VideoCapture(0)

user_id = 1  # You can change this if multiple users
count = 0

print("Capturing face images... Look at the camera.")

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        count += 1
        cv2.rectangle(img, (x,y), (x+w, y+h), (0,255,0), 2)

        file_name = f"User.{user_id}.{count}.jpg"
        cv2.imwrite(os.path.join(dataset_path, file_name), gray[y:y+h, x:x+w])

        cv2.imshow("Capturing...", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if count >= 50:
        break

cam.release()
cv2.destroyAllWindows()
print("Dataset created successfully.")
