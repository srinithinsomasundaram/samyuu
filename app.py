from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import joblib
from datetime import datetime
import hashlib
import json
import os
import pandas as pd

app = FastAPI(title="CKD Prediction System")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def data_path(filename: str) -> str:
    return os.path.join(BASE_DIR, filename)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model and vectorizer (prefer bundled model.pkl)
try:
    bundle_path = data_path("model.pkl")
    if os.path.exists(bundle_path):
        bundle = joblib.load(bundle_path)
        clf = bundle["model"]
        scaler = bundle["scaler"]
    else:
        clf = joblib.load(data_path("ckd_classifier.pkl"))
        scaler = joblib.load(data_path("ckd_vectorizer.pkl"))
except Exception as e:
    print(f"Error loading model files: {e}")
    clf = None
    scaler = None

# Load CSV dataset
try:
    df_patients = pd.read_csv(data_path("merged_patient_clinical_data-Rajvickram.csv"))
except Exception as e:
    print(f"Error loading CSV: {e}")
    df_patients = None

# File-based storage
USERS_FILE = data_path("users_db.json")
PREDICTIONS_FILE = data_path("predictions_db.json")
SUBMISSIONS_FILE = data_path("submissions_db.json")

# Model input columns (order matters)
FEATURE_COLUMNS = ["age", "sc", "al", "hemo", "bp"]


def load_data():
    """Load users and predictions from JSON files"""
    users = {"patients": {}, "doctors": {}}
    predictions = []

    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            users = json.load(f)

    if os.path.exists(PREDICTIONS_FILE):
        with open(PREDICTIONS_FILE, 'r') as f:
            predictions = json.load(f)

    return users, predictions


def save_data(users, predictions):
    """Save users and predictions to JSON files"""
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

    with open(PREDICTIONS_FILE, 'w') as f:
        json.dump(predictions, f, indent=2)


users_db, predictions_db = load_data()


def load_submissions():
    """Load patient submissions from JSON file"""
    if os.path.exists(SUBMISSIONS_FILE):
        with open(SUBMISSIONS_FILE, 'r') as f:
            return json.load(f)
    return []


def save_submissions(submissions):
    """Save patient submissions to JSON file"""
    with open(SUBMISSIONS_FILE, 'w') as f:
        json.dump(submissions, f, indent=2)


submissions_db = load_submissions()


def hash_password(password):
    """Simple password hashing"""
    return hashlib.sha256(password.encode()).hexdigest()


def generate_id(user_type):
    """Generate unique ID for user"""
    prefix = "PAT" if user_type == "patient" else "DOC"
    existing_ids = [u["id"] for u in users_db[f"{user_type}s"].values()]
    num = len(existing_ids) + 1
    new_id = f"{prefix}{num:03d}"
    while new_id in existing_ids:
        num += 1
        new_id = f"{prefix}{num:03d}"
    return new_id


def predict_ckd(params):
    """Make CKD prediction"""
    if clf is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Preserve feature names to match what the scaler was fitted on
    cols = list(getattr(scaler, "feature_names_in_", FEATURE_COLUMNS))
    row = {col: float(params[col]) for col in cols}
    features = pd.DataFrame([row], columns=cols)

    X_scaled = scaler.transform(features)
    pred = clf.predict(X_scaled)[0]
    prob = clf.predict_proba(X_scaled)[0]

    result = "ckd" if pred == 0 else "notckd"
    confidence = max(prob)

    # Determine risk level
    if result == "ckd":
        if confidence > 0.95:
            risk_level = "High"
        elif confidence > 0.80:
            risk_level = "Moderate"
        else:
            risk_level = "Low"
    else:
        risk_level = "Low"

    return {
        "result": "CKD Risk" if result == "ckd" else "No CKD Risk",
        "result_class": result,
        "confidence": round(confidence * 100, 2),
        "ckd_probability": round(prob[0], 4),
        "notckd_probability": round(prob[1], 4),
        "risk_level": risk_level
    }


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Landing page"""
    return templates.TemplateResponse(request, "index.html")


@app.get("/favicon.ico")
async def favicon():
    """Avoid 404s for favicon requests"""
    return Response(status_code=204)


@app.post("/api/register")
async def register(
        username: str = Form(...),
        password: str = Form(...),
        user_type: str = Form(...),
        full_name: str = Form(...),
        age: int = Form(None),
        specialization: str = Form(None)
):
    """Register new user"""
    if user_type not in ["patient", "doctor"]:
        return JSONResponse({"success": False, "message": "Invalid user type"}, status_code=400)

    user_key = f"{user_type}s"

    # Check if username exists
    if username in users_db[user_key]:
        return JSONResponse({"success": False, "message": "Username already exists"}, status_code=400)

    # Create new user
    user_id = generate_id(user_type)
    hashed_pw = hash_password(password)

    new_user = {
        "id": user_id,
        "password": hashed_pw,
        "name": full_name
    }

    if user_type == "patient":
        new_user["age"] = age if age else 0
    else:
        new_user["specialization"] = specialization if specialization else "General"

    users_db[user_key][username] = new_user
    save_data(users_db, predictions_db)

    return JSONResponse({
        "success": True,
        "message": "Registration successful! You can now login.",
        "user_id": user_id
    })


@app.post("/api/login")
async def login(username: str = Form(...), password: str = Form(...), user_type: str = Form(...)):
    """User login"""
    if user_type not in ["patient", "doctor"]:
        return JSONResponse({"success": False, "message": "Invalid user type"}, status_code=400)

    user_db = users_db["patients"] if user_type == "patient" else users_db["doctors"]

    if username in user_db:
        stored_user = user_db[username]
        hashed_pw = hash_password(password)

        if stored_user["password"] == hashed_pw:
            user_info = stored_user.copy()
            user_info.pop("password")
            return JSONResponse({
                "success": True,
                "user_type": user_type,
                "username": username,
                "user_info": user_info
            })

    return JSONResponse({"success": False, "message": "Invalid credentials"}, status_code=401)


@app.post("/api/predict")
async def predict(
        patient_id: str = Form(...),
        age: float = Form(...),
        sc: float = Form(...),
        al: float = Form(...),
        hemo: float = Form(...),
        bp: float = Form(...)
):
    """Make prediction"""
    params = {"age": age, "sc": sc, "al": al, "hemo": hemo, "bp": bp}
    prediction = predict_ckd(params)

    # Save prediction to database
    prediction_record = {
        "id": len(predictions_db) + 1,
        "patient_id": patient_id,
        "timestamp": datetime.now().isoformat(),
        "inputs": params,
        "prediction": prediction
    }
    predictions_db.append(prediction_record)
    save_data(users_db, predictions_db)

    return JSONResponse(prediction)


@app.post("/api/submit-data")
async def submit_data(
        patient_id: str = Form(...),
        age: float = Form(...),
        sc: float = Form(...),
        al: float = Form(...),
        hemo: float = Form(...),
        bp: float = Form(...)
):
    """Store patient submission for later review"""
    submission = {
        "id": len(submissions_db) + 1,
        "patient_id": patient_id,
        "timestamp": datetime.now().isoformat(),
        "inputs": {
            "age": age,
            "sc": sc,
            "al": al,
            "hemo": hemo,
            "bp": bp
        }
    }
    submissions_db.append(submission)
    save_submissions(submissions_db)
    return JSONResponse({"success": True, "submission_id": submission["id"]})


@app.get("/api/history/{patient_id}")
async def get_history(patient_id: str):
    """Get prediction history for a patient"""
    patient_history = [p for p in predictions_db if p["patient_id"] == patient_id]
    return JSONResponse({"success": True, "history": patient_history})


@app.get("/api/all-predictions")
async def get_all_predictions():
    """Get all predictions (for doctors)"""
    return JSONResponse({"success": True, "predictions": predictions_db})


@app.get("/api/search-patients")
async def search_patients(query: str = ""):
    """Search patients from CSV dataset"""
    if df_patients is None:
        return JSONResponse({"success": False, "message": "Dataset not loaded"}, status_code=500)

    if not query:
        # Return first 50 patients if no query
        results = df_patients.head(50).to_dict('records')
    else:
        # Search by patient name or patient id
        mask = (df_patients['patient name'].str.contains(query, case=False, na=False) |
                df_patients['patient id'].str.contains(query, case=False, na=False))
        results = df_patients[mask].to_dict('records')

    return JSONResponse({"success": True, "patients": results})


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
