from flask import Flask, render_template, request
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)

model = load_model("emotion_model.hdf5")

face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

emotion_labels = [
'Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral'
]

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']

    filename = secure_filename(file.filename)
    filepath = app.config['UPLOAD_FOLDER'] + "/" + filename

    file.save(filepath)

    img = cv2.imread(filepath)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(gray,1.3,5)

    emotion = "No Face Detected"

    for (x,y,w,h) in faces:

        roi_gray = gray[y:y+h,x:x+w]
        roi_gray = cv2.resize(roi_gray,(48,48))
        roi = roi_gray/255.0
        roi = np.reshape(roi,(1,48,48,1))

        prediction = model.predict(roi)

        maxindex = int(np.argmax(prediction))

        emotion = emotion_labels[maxindex]

    return render_template(
        "index.html",
        prediction=emotion,
        img_path=filepath
    )


if __name__ == "__main__":
    app.run(debug=True)