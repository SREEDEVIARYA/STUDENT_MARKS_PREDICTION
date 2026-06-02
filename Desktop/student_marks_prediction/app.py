from flask import Flask,render_template,request
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import seaborn as sns

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict',methods=['POST'])
def predict():

    studytime = float(request.form['studytime'])
    g1 = float(request.form['g1'])
    g2 = float(request.form['g2'])
    absences = float(request.form['absences'])

    features = np.array([[studytime,g1,g2,absences]])

    prediction = model.predict(features)

    output = round(prediction[0],2)

    return render_template("index.html",
                           prediction_text=f"Predicted Final Marks: {output}")


@app.route('/visualization')
def visualization():

    data = pd.read_csv("student-mat.csv", sep=";")

    # 1 Study Time vs Final Marks
    plt.figure()
    plt.scatter(data['studytime'], data['G3'])
    plt.xlabel("Study Time")
    plt.ylabel("Final Marks (G3)")
    plt.title("Study Time vs Final Marks")
    plt.savefig("static/studytime_vs_marks.png")
    plt.close()

    # 2 G1 vs Final Marks
    plt.figure()
    plt.scatter(data['G1'], data['G3'])
    plt.xlabel("G1")
    plt.ylabel("Final Marks")
    plt.title("G1 vs Final Marks")
    plt.savefig("static/g1_vs_marks.png")
    plt.close()

    # 3 G2 vs Final Marks
    plt.figure()
    plt.scatter(data['G2'], data['G3'])
    plt.xlabel("G2")
    plt.ylabel("Final Marks")
    plt.title("G2 vs Final Marks")
    plt.savefig("static/g2_vs_marks.png")
    plt.close()

    # 4 Absences vs Final Marks
    plt.figure()
    plt.scatter(data['absences'], data['G3'])
    plt.xlabel("Absences")
    plt.ylabel("Final Marks")
    plt.title("Absences vs Final Marks")
    plt.savefig("static/absences_vs_marks.png")
    plt.close()

    # 5 Heatmap
    plt.figure()
    sns.heatmap(data[['studytime','G1','G2','absences','G3']].corr(), annot=True)
    plt.title("Feature Correlation Heatmap")
    plt.savefig("static/heatmap.png")
    plt.close()

    return render_template("visualization.html")


if __name__ == "__main__":
    app.run(debug=True)