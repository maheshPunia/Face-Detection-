import cv2

# Load the pre-trained face detector from OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open webcam (0 = default webcam)
cap = cv2.VideoCapture(0)

# Flag to store only one face
face_saved = False

while True:
    # Read frame from webcam
    ret, frame = cap.read()

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces using Haar cascade
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for i, (x, y, w, h) in enumerate(faces):
        # Draw rectangle around the face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Save only one face image
        if not face_saved:
            face_img = frame[y:y+h, x:x+w]
            cv2.imwrite(f"face1.jpg", face_img)
            print("✅ Face saved as face1.jpg")
            face_saved = True

        break  # Only detect and save one face

    # Display the video with detection
    cv2.imshow('Face Detection', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
