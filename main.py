from fastapi import FastAPI
from pydantic import BaseModel
import requests
import json
import os
from datetime import datetime
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# ✅ Load environment variables (for local + Render)
load_dotenv()

app = FastAPI(title="Task 2 - Review Prediction API")

# ✅ Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ OpenRouter Config
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = "mistralai/mistral-7b-instruct"

DATA_FILE = "../data/submissions.json"

# ✅ Request model
class ReviewRequest(BaseModel):
    rating: int
    review: str


# ✅ Save data safely
def save_submission(entry):
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)

    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w") as f:
            json.dump([], f)

    with open(DATA_FILE, "r") as f:
        data = json.load(f)

    data.append(entry)

    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=4)


# ✅ ✅ FIXED OPENROUTER API CALL (THIS FIXES YOUR 401 ERROR)
def get_openrouter_response(prompt):
    if not OPENROUTER_API_KEY:
        return "ERROR: OpenRouter API Key is missing"

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://fynd-task2-backend.onrender.com",
        "X-Title": "Fynd AI Intern Task"
    }

    data = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are an expert product review analyst."},
            {"role": "user", "content": prompt}
        ]
    }

    try:
        response = requests.post(url, headers=headers, json=data, timeout=30)

        if response.status_code == 200:
            result = response.json()
            return result["choices"][0]["message"]["content"]
        else:
            return f"ERROR: {response.status_code} - {response.text}"

    except Exception as e:
        return f"ERROR: AI request failed - {str(e)}"


# ✅ USER API
@app.post("/predict")
def predict_rating(data: ReviewRequest):

    prompt = f"""
The user gave a rating of {data.rating} stars.

Review:
"{data.review}"

Return ONLY valid JSON in this format:
{{
  "predicted_stars": {data.rating},
  "summary": "...",
  "action": "..."
}}
"""

    llm_result = get_openrouter_response(prompt)

    entry = {
        "rating": data.rating,
        "review": data.review,
        "ai_response": llm_result,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    save_submission(entry)

    return entry


# ✅ ADMIN API
@app.get("/admin")
def get_all_submissions():
    if not os.path.exists(DATA_FILE):
        return []

    with open(DATA_FILE, "r") as f:
        return json.load(f)
