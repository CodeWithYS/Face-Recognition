import cv2

# Load Haar cascade
face_cap = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

video_cap = cv2.VideoCapture(0)

while True:
    ret, video_data = video_cap.read()
    if not ret:
        break

    # Flip the frame to avoid mirror effect
    video_data = cv2.flip(video_data, 1)

    # Convert to grayscale
    col = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cap.detectMultiScale(col, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))

    # Draw rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(video_data, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("video_live", video_data)

    # Quit on 'q'
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# ✅ Properly release camera and close windows
video_cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)   # extra line to forcefully close windows on some systems
