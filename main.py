import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="AgriMotion ML DSS Service")

# Muat model saat service pertama kali aktif
MODEL_PATH = (
    "models/dss_fertilizer_model.joblib"
    if os.path.exists("models/dss_fertilizer_model.joblib")
    else "dss_fertilizer_model.joblib"
)
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Peringatan: Gagal memuat model: {e}")

class SensorPredictionPayload(BaseModel):
    demplot_id: int
    hst: int
    soil_moisture: float
    soil_ph: float
    soil_n: float
    soil_p: float
    soil_k: float
    temperature: float
    humidity: float
    days_since_last_fert: int
    accum_fert_7d: float

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict_dosage(data: SensorPredictionPayload):
    if model is None:
        raise HTTPException(status_code=500, detail="Model ML belum dimuat di server.")
    
    # Konversi payload ke DataFrame sesuai urutan fitur saat training
    input_df = pd.DataFrame([{
        "demplot_id": data.demplot_id,
        "hst": data.hst,
        "days_since_last_fert": data.days_since_last_fert,
        "accum_fert_7d": data.accum_fert_7d,
        "soil_moisture": data.soil_moisture,
        "soil_ph": data.soil_ph,
        "soil_n": data.soil_n,
        "soil_p": data.soil_p,
        "soil_k": data.soil_k,
        "temperature": data.temperature,
        "humidity": data.humidity
    }])
    
    pred = model.predict(input_df)[0]
    
    # Terapkan guardrail fisik: tidak boleh negatif
    safe_pred = max(0.0, float(pred))
    
    return {
        "demplot_id": data.demplot_id,
        "recommended_grams": round(safe_pred, 1),
        "status": "success"
    }