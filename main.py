import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="AgriMotion ML DSS & EWS Service")

# Base directory for absolute path resolution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load DSS Fertilizer Model
DSS_MODEL_PATH = os.path.join(BASE_DIR, "models", "dss_fertilizer_model.joblib")
if not os.path.exists(DSS_MODEL_PATH):
    alt_dss = os.path.join(BASE_DIR, "dss_fertilizer_model.joblib")
    if os.path.exists(alt_dss):
        DSS_MODEL_PATH = alt_dss

try:
    dss_model = joblib.load(DSS_MODEL_PATH)
except Exception as e:
    dss_model = None
    print(f"Peringatan: Gagal memuat model DSS: {e}")

# 2. Load EWS Caterpillar Model
EWS_MODEL_PATH = os.path.join(BASE_DIR, "models", "ews_caterpillar_model.joblib")
if not os.path.exists(EWS_MODEL_PATH):
    alt_ews = os.path.join(BASE_DIR, "ews_caterpillar_model.joblib")
    if os.path.exists(alt_ews):
        EWS_MODEL_PATH = alt_ews

try:
    ews_model = joblib.load(EWS_MODEL_PATH)
except Exception as e:
    ews_model = None
    print(f"Peringatan: Gagal memuat model EWS: {e}")


# --- Pydantic Schemas ---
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

class EwsPredictionPayload(BaseModel):
    demplot_id: int
    hst: int
    temperature: float
    humidity: float
    light_lux: float
    temp_mean_24h: float
    humidity_mean_24h: float
    consecutive_hours_ideal: int
    is_night_or_dim: int


# --- Endpoints ---
@app.get("/health")
def health_check():
    return {
        "status": "ok", 
        "dss_model_loaded": dss_model is not None,
        "ews_model_loaded": ews_model is not None
    }

@app.post("/predict")
def predict_dosage(data: SensorPredictionPayload):
    if dss_model is None:
        raise HTTPException(status_code=500, detail="Model DSS belum dimuat di server.")
    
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
    
    pred = dss_model.predict(input_df)[0]
    
    # Terapkan guardrail fisik: tidak boleh negatif
    safe_pred = max(0.0, float(pred))
    
    return {
        "demplot_id": data.demplot_id,
        "recommended_grams": round(safe_pred, 1),
        "status": "success"
    }

@app.post("/predict-ews")
def predict_caterpillar_risk(data: EwsPredictionPayload):
    if ews_model is None:
        raise HTTPException(status_code=500, detail="Model EWS belum dimuat di server.")
    
    # Konversi payload ke DataFrame sesuai urutan fitur saat training
    input_df = pd.DataFrame([{
        "demplot_id": data.demplot_id,
        "hst": data.hst,
        "temperature": data.temperature,
        "humidity": data.humidity,
        "light_lux": data.light_lux,
        "temp_mean_24h": data.temp_mean_24h,
        "humidity_mean_24h": data.humidity_mean_24h,
        "consecutive_hours_ideal": data.consecutive_hours_ideal,
        "is_night_or_dim": data.is_night_or_dim
    }])
    
    pred_class = int(ews_model.predict(input_df)[0])
    
    # Hitung probabilitas (confidence)
    confidence = 1.0
    if hasattr(ews_model, "predict_proba"):
        try:
            probs = ews_model.predict_proba(input_df)[0]
            if hasattr(ews_model, "classes_") and pred_class in ews_model.classes_:
                class_idx = list(ews_model.classes_).index(pred_class)
                confidence = float(probs[class_idx])
            else:
                confidence = float(max(probs))
        except Exception:
            confidence = 1.0
    
    # Mapping label risiko
    label_map = {0: "Aman", 1: "Waspada", 2: "Bahaya"}
    risk_label = label_map.get(pred_class, "Unknown")
    
    return {
        "status": "success",
        "demplot_id": data.demplot_id,
        "risk_level": pred_class,
        "risk_label": risk_label,
        "confidence": round(confidence, 2)
    }
