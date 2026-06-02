import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("student-mat.csv", sep=";")

# Features
X = data[['studytime','G1','G2','absences']]

# Target
y = data['G3']

# Train Test Split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train,y_train)

# Save model
pickle.dump(model,open("model.pkl","wb"))

print("Model trained successfully")