
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Sample synthetic dataset
data = pd.DataFrame({
    "amount": [100, 2000, 5000, 10000, 50, 7000, 300],
    "oldbalanceOrg": [500, 3000, 6000, 15000, 100, 9000, 500],
    "newbalanceOrig": [400, 1000, 1000, 5000, 50, 2000, 200],
    "oldbalanceDest": [0, 0, 2000, 5000, 0, 3000, 0],
    "newbalanceDest": [100, 2000, 7000, 15000, 50, 10000, 300],
    "isFraud": [0, 0, 1, 1, 0, 1, 0]
})

X = data.drop("isFraud", axis=1)
y = data["isFraud"]

model = RandomForestClassifier()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
