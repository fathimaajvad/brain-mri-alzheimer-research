from fastapi import FastAPI, File, UploadFile
import shutil
import os

from multimodal.diagnosis_engine import diagnose

app = FastAPI(title="Alzheimer Diagnosis API")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def home():
    return {"message": "AI Alzheimer Diagnosis API running"}


@app.post("/diagnose")
async def run_diagnosis(file: UploadFile = File(...), symptoms: str = "Not provided"):

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = diagnose(file_path, symptoms)

    return result