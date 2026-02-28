
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    features = [
        float(request.form["amount"]),
        float(request.form["oldbalanceOrg"]),
        float(request.form["newbalanceOrig"]),
        float(request.form["oldbalanceDest"]),
        float(request.form["newbalanceDest"])
    ]
    
    prediction = model.predict([features])[0]
    
    if prediction == 1:
        result = "⚠️ Fraudulent Transaction Detected"
    else:
        result = "✅ Legitimate Transaction"
    
    return render_template("result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
