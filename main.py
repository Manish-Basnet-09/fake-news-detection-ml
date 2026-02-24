from fastapi import FastAPI
import joblib
from pydantic import BaseModel
import os
import uvicorn

app = FastAPI(title="Fake News Detection API")

# ======================
# Load model + vectorizer
# ======================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "model", "svm_model.pkl")
tfidf_path = os.path.join(BASE_DIR, "model", "tfidf.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(tfidf_path)

# ======================
# Request schema
# ======================
class NewsInput(BaseModel):
    text: str

# ======================
# Routes
# ======================
@app.get("/")
def home():
    return {"message": "Fake News Detection API is running"}

@app.post("/predict")
def predict_news(data: NewsInput):
    vect_text = vectorizer.transform([data.text])
    pred = model.predict(vect_text)[0]

    return {
        "prediction": int(pred),
        "label": "Real" if pred == 1 else "Fake"
    }

# Run the server
if __name__ == "__main__":
    print("Server started! Go to http://127.0.0.1:8000/docs to see the Swagger UI.")
    uvicorn.run(app, host="127.0.0.1", port=8000)