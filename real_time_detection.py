import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense 
from tensorflow.keras.models import load_model




model = load_model('emotion_model.hdf5', compile=False)


print("Model Input Shape:", model.input_shape)
print("Model Output Shape:", model.output_shape)
# model = Sequential([
#     Conv2D(32,(3,3), activation='relu', input_shape=(48,48,1)),
#     MaxPooling2D(2,2),
#     Conv2D(64, (3,3), activation='relu'),
#     MaxPooling2D(2,2),
#     Flatten(),
#     Dense(128, activation='relu'),
#     Dense(7, activation='softmax')
# ])


model.compile(optimizer='adam', loss='categorical_crossentropy')

emotion_labels=['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

print("Starting Emotion Detection... Press 'Q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
      
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    
    faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=6,
    minSize=(120,120)
)
       
    for (x, y, w, h) in faces:
        if w < 120 or h < 120:
            continue
        
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        face = clahe.apply(face)
        #face = cv2.GaussianBlur(face, (1,1), 0)

        face = face.astype("float32") / 255.0
        face = np.clip(face, 0.0, 1.0)


        face = np.expand_dims(face, axis=-1)
        face = np.expand_dims(face, axis=0)
        prediction = model.predict(face, verbose=0)[0]
        print("-"*40)

        for label, prob in zip(emotion_labels, prediction):
            print(f"{label:<10}: {prob:.3f}")
        emotion_index = np.argmax(prediction)
        confidence = prediction[emotion_index]

        if confidence >= 0.60:
                emotion = emotion_labels[emotion_index]
        else:
                emotion = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        text = f"{emotion} ({confidence*100:.1f}%)"
        cv2.putText(frame,
                    text,
                    (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2)
        
        

    cv2.imshow('Real-Time Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()