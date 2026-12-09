import joblib
from fastapi import FastAPI
from app.schemas import MessageInput

app = FastAPI(title="Spam Classifier API")

model = joblib.load("models/spam_classifier.pkl")


@app.get("/")
def home():
    return {"message": "Spam Classifier API is running!"}


@app.post("/predict")
def predict_spam(data: MessageInput):

    prediction = model.predict([data.message])

    return {
        "message": data.message,
        "raw_prediction": str(prediction[0]),
        "prediction": (
            "Spam" if str(prediction[0]).lower() == "spam"
            else "Not Spam"
        )
    }