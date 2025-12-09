import pickle
import numpy as np

model, scaler = pickle.load(open("model.pkl", "rb"))

def predict_diabetes():
    print("\n--- Diabetes Prediction System ---\n")

    Preg = float(input("Pregnancies: "))
    Glu = float(input("Glucose Level: "))
    BP = float(input("Blood Pressure: "))
    Skin = float(input("Skin Thickness: "))
    Ins = float(input("Insulin Level: "))
    BMI = float(input("BMI: "))
    DPF = float(input("Diabetes Pedigree Function: "))
    Age = float(input("Age: "))

    features = np.array([[Preg, Glu, BP, Skin, Ins, BMI, DPF, Age]])
    features = scaler.transform(features)

    prediction = model.predict(features)

    if prediction[0] == 1:
        print("\n🛑 Patient is *Diabetic*")
    else:
        print("\n✅ Patient is *Not Diabetic*")

predict_diabetes()