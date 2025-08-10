import cv2

# Chargement des modèles Haarcascade
face_detect = cv2.CascadeClassifier("data/haarcascade_frontalface_default.xml")
eye_detect = cv2.CascadeClassifier("data/haarcascade_eye.xml")

# Ouvre la webcam (0 = webcam par défaut)
s = cv2.VideoCapture(0)

while True:
    st, frame = s.read()
    if not st:
        break

    # Conversion en niveaux de gris
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Détection des visages
    faces = face_detect.detectMultiScale(gray_frame, 1.3, 7)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        face_only = frame[y:y+h, x:x+w]

        # Détection des yeux
        eyes = eye_detect.detectMultiScale(face_only)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(face_only, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

    # Affichage
    cv2.imshow("Détection en direct", frame)

    # Quitter avec "x"
    if cv2.waitKey(15) & 0xFF == ord("x"):
        break

s.release()
cv2.destroyAllWindows()
