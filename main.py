from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

import os
import json
import requests
from datetime import datetime
from typing import List, Dict, Any

# ---------------------------------------------------------
# 1. Load environment variables from .env
# ---------------------------------------------------------
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise RuntimeError("❌ OPENROUTER_API_KEY not found. Please set it in .env or Render env vars.")

# Model to use on OpenRouter
MODEL = "mistralai/mistral-7b-instruct"

# Where to store submissions (same folder as main.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "submissions.json")

# ---------------------------------------------------------
# 2. FastAPI app + CORS for frontend
# ---------------------------------------------------------
app = FastAPI(title="Task 2 - Review Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # you can restrict this to your GitHub Pages URL later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# 3. Pydantic models
# ---------------------------------------------------------
class ReviewRequest(BaseModel):
    rating: int
    review: str


# ---------------------------------------------------------
# 4. Helper functions for file storage
# ---------------------------------------------------------
def _load_existing_submissions() -> List[Dict[str, Any]]:
    """Load current submissions from the JSON file, or return empty list."""
    if not os.path.exists(DATA_FILE):
        return []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            # If file is corrupted, start fresh
            return []


def save_submission(entry: Dict[str, Any]) -> None:
    """Append a new submission to the JSON file."""
    data = _load_existing_submissions()
    data.append(entry)

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# ---------------------------------------------------------
# 5. OpenRouter call
# ---------------------------------------------------------
def clean_llm_output(text: str) -> str:
    """
    Remove ```json ... ``` wrappers if the model returns markdown-style code fences.
    """
    if not text:
        return text

    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    return cleaned


def get_openrouter_response(prompt: str) -> str:
    """
    Call OpenRouter chat completion API and return the model's text output.
    If something goes wrong, return a readable error string.
    """
    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # These two are recommended by OpenRouter
        "HTTP-Referer": "https://fynd-task2-backend.onrender.com",
        "X-Title": "Fynd Task 2",
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
    except Exception as e:
        return f"ERROR calling OpenRouter: {e}"

    if response.status_code != 200:
        # Return a simple error string (you can also raise HTTPException if you prefer)
        return f"ERROR {response.status_code}: {response.text}"

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"ERROR parsing OpenRouter response: {e}"

    return clean_llm_output(content)


# ---------------------------------------------------------
# 6. API Endpoints
# ---------------------------------------------------------
@app.post("/predict")
def predict_rating(data: ReviewRequest) -> Dict[str, Any]:
    """
    User-facing endpoint.
    - Takes rating + review
    - Calls OpenRouter for AI JSON response
    - Saves everything to submissions.json
    - Returns the full entry
    """

    prompt = f"""
The user gave a rating of {data.rating} stars.

Review:
"{data.review}"

Return ONLY valid JSON in this exact format (no extra text):

{{
  "predicted_stars": {data.rating},
  "summary": "A short summary of the review and sentiment.",
  "action": "Recommended next action for the admin."
}}
"""

    llm_result = get_openrouter_response(prompt)

    entry = {
        "rating": data.rating,
        "review": data.review,
        "ai_response": llm_result,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    save_submission(entry)

    return entry


@app.get("/admin")
def get_all_submissions() -> List[Dict[str, Any]]:
    """
    Admin endpoint.
    Returns the list of all stored submissions.
    """
    return _load_existing_submissions()
