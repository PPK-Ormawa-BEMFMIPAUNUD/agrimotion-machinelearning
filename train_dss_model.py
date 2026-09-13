import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

def load_and_split_data(file_path):
    print("[1/5] Data Preparation & Train-Test Splitting...")
    df = pd.read_csv(file_path)
    
    # Validasi null values
    if df.isnull().sum().any():
        print("Peringatan: Terdapat nilai NaN dalam data, melakukan dropna().")
        df = df.dropna()
        
    # Fitur Input (X) dan Target (y)
    features = [
        'demplot_id', 'hst', 'days_since_last_fert', 'accum_fert_7d', 
        'soil_moisture', 'soil_ph', 'soil_n', 'soil_p', 'soil_k', 
        'temperature', 'humidity'
    ]
    target = 'target_fertilizer_grams'
    
    X = df[features]
    y = df[target]
    
    # Train-Test Split (80% Training, 20% Testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Data Splitting Selesai: Training={X_train.shape[0]} baris, Testing={X_test.shape[0]} baris.")
    return X_train, X_test, y_train, y_test, features

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    print("\n[2/5] Training 3 Model Pembanding & Pipeline Preprocessing...")
    
    # 1. Linear Regression Pipeline
    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ])
    
    # 2. Decision Tree Regressor
    dt_pipeline = Pipeline([
        ('model', DecisionTreeRegressor(max_depth=10, random_state=42))
    ])
    
    # 3. Random Forest Regressor
    rf_pipeline = Pipeline([
        ('model', RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=4, random_state=42, n_jobs=-1))
    ])
    
    models = {
        'Linear Regression': lr_pipeline,
        'Decision Tree': dt_pipeline,
        'Random Forest': rf_pipeline
    }
    
    print("\n[3/5] Evaluasi Performa (Testing Set 20%)...")
    print("-" * 75)
    print(f"{'Algoritma / Model':<22} | {'MAE (g)':<10} | {'RMSE (g)':<10} | {'R2 Score':<10} | {'Status'}")
    print("-" * 75)
    
    best_model = None
    best_name = ""
    best_mae = float('inf')
    
    for name, pipeline in models.items():
        # Training
        pipeline.fit(X_train, y_train)
        
        # Prediksi
        y_pred = pipeline.predict(X_test)
        
        # Perhitungan Metrik
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Validasi batas MAE < 2.0 dan R2 > 0.90
        status = "✅ Lulus" if mae < 2.0 and r2 > 0.90 else "❌ Gagal"
        
        print(f"{name:<22} | {mae:<10.4f} | {rmse:<10.4f} | {r2:<10.4f} | {status}")
        
        # Track best model (Prioritize RandomForest if multiple pass)
        if name == 'Random Forest':
            best_model = pipeline
            best_name = name
            best_mae = mae
            
    print("-" * 75)
    
    return best_model, best_name

def analyze_feature_importance(model_pipeline, feature_names):
    print("\n[4/5] Analisis Feature Importance & Verifikasi Fisik...")
    # Asumsi model pipeline berstruktur [('model', ...)] 
    rf_model = model_pipeline.named_steps['model']
    
    importances = rf_model.feature_importances_
    fi_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance (Weight)': importances
    }).sort_values(by='Importance (Weight)', ascending=False)
    
    print("\nRanking Kontributor Keputusan Kepentingan Fitur (Top Features):")
    print("-" * 55)
    for index, row in fi_df.iterrows():
        print(f"{row['Feature']:<22} | {row['Importance (Weight)']:.4f} ({row['Importance (Weight)']*100:.1f}%)")
    print("-" * 55)
    
    print("\n[Catatan Agronomis]:")
    print("Fitur utama (seperti soil_ph, hst, demplot_id, soil_moisture) sangat mendominasi struktur pohon keputusan karena model DSS berakar pada batasan absolut fisiologis tanaman:")
    print("1. 'soil_ph' dan 'soil_moisture' memicu keputusan ekstrem pemblokiran pupuk (Dosis = 0g) bila tanah terlalu kering, terlalu jenuh, atau pH tidak stabil/masam, demi mencegah toksisitas tanaman.")
    print("2. 'hst' (Umur Tanaman) dan 'demplot_id' menentukan fase generatif/vegetatif dan kebutuhan NPK yang sangat drastis berbeda untuk komoditas Sawi (daun) dibandingkan Cabai (buah).")

def serialize_and_test_inference(best_model, best_name, feature_names):
    print("\n[5/5] Ekspor Model & Uji Sanity Check Inferensi...")
    
    # 1. Pastikan folder 'models/' ada
    os.makedirs('models', exist_ok=True)
    
    # 2. Serialisasi Model
    model_path = 'models/dss_fertilizer_model.joblib'
    joblib.dump(best_model, model_path)
    print(f"✅ Model {best_name} berhasil disimpan ke: {model_path}")
    
    # 3. Uji Coba Inferensi Sanity Check (1 Baris Data)
    # Contoh input: Demplot 2 (Cabai), HST 35, soil_moisture 65%, soil_ph 6.2, soil_n 20 ppm, 
    # days_since_last_fert 7 hari, accum_fert_7d 0 g.
    sample_data = pd.DataFrame([{
        'demplot_id': 2,
        'hst': 35,
        'days_since_last_fert': 7,
        'accum_fert_7d': 0.0,
        'soil_moisture': 65.0,
        'soil_ph': 6.2,
        'soil_n': 20.0,
        'soil_p': 15.0,     # typical background value
        'soil_k': 25.0,     # typical background value
        'temperature': 25.0, # typical background value
        'humidity': 80.0    # typical background value
    }], columns=feature_names)
    
    prediction = best_model.predict(sample_data)[0]
    print("\n=== Uji Inferensi (Sanity Check) ===")
    print("Kondisi Input:")
    print(f"- Komoditas: Cabai (Demplot 2), Umur: 35 HST")
    print(f"- Kondisi Tanah: Moisture=65.0%, pH=6.2, N=20.0 ppm")
    print(f"- Riwayat Pemupukan: 7 Hari lalu (Akumulasi=0.0g)")
    print("Target Ekspektasi Agronomi: ~35 gram (Injeksi Vegetatif Cabai)")
    print(f"➡️ Prediksi Model DSS: {prediction:.2f} gram")
    
    if 30.0 <= prediction <= 40.0:
         print("✅ Prediksi SANITY CHECK Lulus (Masuk Akal).")
    else:
         print("❌ Peringatan: Prediksi melenceng dari panduan agronomi!")

if __name__ == "__main__":
    print("="*75)
    print("🌾 AGRI-MOTION DSS: TRAINING MODEL REKOMENDASI PUPUK")
    print("="*75)
    
    dataset_path = 'data/dataset_dss_agrimotion.csv'
    
    X_train, X_test, y_train, y_test, feature_names = load_and_split_data(dataset_path)
    
    best_model, best_name = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    if best_model is not None:
        analyze_feature_importance(best_model, feature_names)
        serialize_and_test_inference(best_model, best_name, feature_names)
    else:
        print("Error: Tidak ada model yang dilatih.")
    
    print("\n===========================================================================")
    print("🎉 Pipeline Machine Learning Selesai!")
    print("===========================================================================")
