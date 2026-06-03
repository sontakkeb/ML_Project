from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles 
import joblib
import re
import os

app = FastAPI()
app.mount("/static",StaticFiles(directory="static"),name="static")
templates = Jinja2Templates(directory="templates")

# Load trained model
model_path = os.path.join("model", "model.pkl")
model, vectorizer = joblib.load(model_path)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "input": ""})

@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, text: str = Form(...)):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    result = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": "Real News" if result == 1 else "Fake News",
            "fake": round(prob[0] * 100, 2),
            "real": round(prob[1] * 100, 2),
            "input": text
        }
    )