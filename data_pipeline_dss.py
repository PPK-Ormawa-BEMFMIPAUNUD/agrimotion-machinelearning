import pandas as pd
import numpy as np
import datetime
import os

def load_and_clean_telemetry(file_path, planting_date_str="2026-08-09"):
    print("[1/5] Membaca dan membersihkan data telemetri riil...")
    df = pd.read_csv(file_path)
    
    # 1. Format timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')
    df['date'] = df['timestamp'].dt.date
    
    # 2. Hitung HST dan potong 1 <= HST <= 35
    planting_date = pd.to_datetime(planting_date_str).date()
    df['hst'] = (df['date'] - planting_date).apply(lambda x: x.days) + 1
    df = df[(df['hst'] >= 1) & (df['hst'] <= 35)].copy()
    
    # 3. Tangani anomali (Clamping NPK, pH, soilMoisture)
    df['soilMoisture'] = df['soilMoisture'].clip(0.0, 100.0)
    df['ph'] = df['ph'].clip(4.0, 8.5)
    df['nitrogen'] = df['nitrogen'].clip(lower=0.0)
    df['phosphorus'] = df['phosphorus'].clip(lower=0.0)
    df['potassium'] = df['potassium'].clip(lower=0.0)
    
    # 4. Tangani suhu dan kelembapan (drop-out <= 0)
    df.loc[df['temperature'] <= 0, 'temperature'] = np.nan
    df.loc[df['humidity'] <= 0, 'humidity'] = np.nan
    
    return df

def aggregate_hourly(df):
    print("[2/5] Melakukan agregasi data per jam per demplot...")
    # Resample rata-rata per jam
    hourly = df.groupby(['deviceId', df['timestamp'].dt.floor('h')]).agg({
        'nitrogen': 'mean',
        'phosphorus': 'mean',
        'potassium': 'mean',
        'ph': 'mean',
        'soilMoisture': 'mean',
        'temperature': 'mean',
        'humidity': 'mean',
        'hst': 'min'
    }).reset_index()
    
    # Imputasi suhu dan kelembapan yang kosong (menggunakan mean ambient area per jam)
    site_hourly_env = hourly.groupby('timestamp')[['temperature', 'humidity']].mean().interpolate(method='time').bfill().ffill()
    hourly['temperature'] = hourly['temperature'].fillna(hourly['timestamp'].map(site_hourly_env['temperature'])).round(2)
    hourly['humidity'] = hourly['humidity'].fillna(hourly['timestamp'].map(site_hourly_env['humidity'])).round(2)
    
    # Mapping deviceId ke demplot_id dan crop_name
    dev_map = {
        '10000000-0000-0000-0000-000000000001': (0, 'Bunga Pacah'),
        '20000000-0000-0000-0000-000000000001': (1, 'Sayuran Hijau'),
        '30000000-0000-0000-0000-000000000001': (2, 'Cabai')
    }
    hourly['demplot_id'] = hourly['deviceId'].map(lambda x: dev_map[x][0])
    hourly['crop_name'] = hourly['deviceId'].map(lambda x: dev_map[x][1])
    
    # Rename ke skema baku akhir
    hourly = hourly.rename(columns={
        'soilMoisture': 'soil_moisture',
        'ph': 'soil_ph',
        'nitrogen': 'soil_n',
        'phosphorus': 'soil_p',
        'potassium': 'soil_k'
    })
    
    # Setup riwayat pemupukan untuk telemetri riil (sesuai status baseline tanpa fertisasi selama 35 hari)
    hourly['days_since_last_fert'] = hourly['hst']
    hourly['accum_fert_7d'] = 0.0
    
    return hourly

def compute_baseline_statistics(df_hourly):
    print("\n[3/5] Laporan Statistik Baseline Data Riil:")
    features = ['soil_moisture', 'soil_ph', 'soil_n', 'soil_p', 'soil_k', 'temperature', 'humidity']
    def p10(x): return np.percentile(x.dropna(), 10)
    def p90(x): return np.percentile(x.dropna(), 90)
    
    for d_id, group in df_hourly.groupby('demplot_id'):
        c_name = group['crop_name'].iloc[0]
        print(f"\n=== Demplot {d_id} ({c_name}) ===")
        stats = group[features].agg(['mean', 'median', 'std', 'min', 'max', p10, p90]).T
        print(stats.round(2).to_string())
    print("-" * 50 + "\n")

def compute_ground_truth(row, add_noise=True, seed=42):
    """
    Logika pelabelan target ground truth secara deterministik
    berdasarkan aturan dss_ground_truth_rules.csv
    """
    d_id = int(row['demplot_id'])
    hst = row['hst']
    sm = row['soil_moisture']
    ph = row['soil_ph']
    n = row['soil_n']
    days_fert = row['days_since_last_fert']
    accum_fert = row['accum_fert_7d']

    # Jika baru dipupuk dalam < 7 hari (accum > 0) maka tidak boleh ditambahkan
    if accum_fert > 0:
        return 0.0

    target = 0.0
    if d_id == 0: # Bunga Pacah
        if 15 <= hst <= 40:
            if (50.0 <= sm <= 75.0) and (5.5 <= ph <= 6.8) and (n <= 35.0) and (days_fert >= 10):
                target = 70.0
        elif 41 <= hst <= 70:
            if (50.0 <= sm <= 75.0) and (5.5 <= ph <= 6.8) and (n <= 30.0) and (days_fert >= 14):
                target = 65.0
    elif d_id == 1: # Sayuran Hijau (Sawi)
        if 10 <= hst <= 20:
            if (55.0 <= sm <= 75.0) and (6.0 <= ph <= 7.0) and (n <= 45.0) and (days_fert >= 7):
                target = 100.0
        elif 21 <= hst <= 28:
            if (55.0 <= sm <= 75.0) and (6.0 <= ph <= 7.0) and (n <= 40.0) and (days_fert >= 7):
                target = 100.0
    elif d_id == 2: # Cabai
        if 15 <= hst <= 35:
            if (60.0 <= sm <= 80.0) and (5.5 <= ph <= 6.8) and (n <= 40.0) and (days_fert >= 7):
                target = 35.0
        elif 36 <= hst <= 60:
            if (60.0 <= sm <= 80.0) and (5.5 <= ph <= 6.8) and (n <= 35.0) and (days_fert >= 7):
                target = 40.0
        elif 61 <= hst <= 90:
            if (60.0 <= sm <= 80.0) and (5.5 <= ph <= 6.8) and (n <= 30.0) and (days_fert >= 7):
                target = 35.0

    if target > 0.0 and add_noise:
        # Gaussian noise terkontrol +- 5%
        rng = np.random.default_rng(seed + int(hst) + int(sm) + int(d_id))
        noise = np.clip(rng.normal(0, 0.02 * target), -0.05 * target, 0.05 * target)
        target = round(target + noise, 2)
        
    return target

def generate_demplot_synthetic(demplot_id, crop_name, max_hst, seed=42, n_samples=800):
    rng = np.random.default_rng(seed)
    rows = []
    
    # 45% sample memenuhi syarat (eligible active dosage), 55% sample kondisi penundaan (ineligible/0g)
    n_eligible = int(n_samples * 0.45)
    n_ineligible = n_samples - n_eligible

    # 1. Eligible (dosis aktif)
    for _ in range(n_eligible):
        if demplot_id == 0: # Pacah (1-70 HST)
            phase = rng.choice(['susulan1', 'susulan2'])
            if phase == 'susulan1':
                hst = rng.integers(15, 41)
                days_fert = rng.integers(10, 25)
                n = rng.uniform(5, 34.5)
            else:
                hst = rng.integers(41, 71)
                days_fert = rng.integers(14, 28)
                n = rng.uniform(5, 29.5)
            moisture = rng.uniform(52.0, 74.0)
            ph = rng.uniform(5.6, 6.7)
            accum_fert = 0.0
            
        elif demplot_id == 1: # Sawi (1-45 HST)
            phase = rng.choice(['susulan1', 'susulan2'])
            if phase == 'susulan1':
                hst = rng.integers(10, 21)
                n = rng.uniform(10, 44.0)
            else:
                hst = rng.integers(21, 29)
                n = rng.uniform(10, 39.0)
            days_fert = rng.integers(7, 20)
            moisture = rng.uniform(56.0, 74.0)
            ph = rng.uniform(6.1, 6.9)
            accum_fert = 0.0
            
        elif demplot_id == 2: # Cabai (1-90 HST)
            phase = rng.choice(['susulan1', 'susulan2', 'susulan3'])
            if phase == 'susulan1':
                hst = rng.integers(15, 36)
                n = rng.uniform(5, 39.0)
            elif phase == 'susulan2':
                hst = rng.integers(36, 61)
                n = rng.uniform(5, 34.0)
            else:
                hst = rng.integers(61, 91)
                n = rng.uniform(5, 29.0)
            days_fert = rng.integers(7, 25)
            moisture = rng.uniform(62.0, 78.0)
            ph = rng.uniform(5.6, 6.7)
            accum_fert = 0.0

        p = rng.uniform(10, 60)
        k = rng.uniform(20, 80)
        temp = rng.uniform(20.0, 32.0)
        hum = rng.uniform(65.0, 95.0)
        ts = pd.to_datetime('2026-08-09') + pd.Timedelta(days=int(hst)-1, hours=int(rng.integers(0, 24)))
        
        rows.append({
            'timestamp': ts,
            'demplot_id': demplot_id,
            'crop_name': crop_name,
            'hst': hst,
            'soil_moisture': round(moisture, 2),
            'soil_ph': round(ph, 2),
            'soil_n': round(n, 2),
            'soil_p': round(p, 2),
            'soil_k': round(k, 2),
            'temperature': round(temp, 2),
            'humidity': round(hum, 2),
            'days_since_last_fert': days_fert,
            'accum_fert_7d': accum_fert
        })

    # 2. Ineligible (dosis 0 - stres agronomis/kondisi tak ideal)
    for _ in range(n_ineligible):
        reason = rng.choice([
            'early_stage', 'harvest_stop', 'dry_soil', 'saturated_soil',
            'acidic_soil', 'alkaline_soil', 'high_nitrogen', 'recent_fert'
        ])
        hst = rng.integers(1, max_hst + 1)
        moisture = rng.uniform(52.0, 75.0)
        ph = rng.uniform(5.6, 6.8)
        n = rng.uniform(10, 35.0)
        days_fert = rng.integers(10, 25)
        accum_fert = 0.0

        if reason == 'early_stage':
            hst = rng.integers(1, 10 if demplot_id == 1 else 15)
        elif reason == 'harvest_stop':
            if demplot_id == 1:
                hst = rng.integers(29, 46)
            else:
                hst = rng.integers(1, max_hst + 1)
                days_fert = rng.integers(0, 5)
        elif reason == 'dry_soil':
            moisture = rng.uniform(20.0, 48.0 if demplot_id != 2 else 58.0)
        elif reason == 'saturated_soil':
            moisture = rng.uniform(76.0 if demplot_id == 1 else 82.0, 96.0)
        elif reason == 'acidic_soil':
            ph = rng.uniform(4.0, 5.3)
        elif reason == 'alkaline_soil':
            ph = rng.uniform(7.1, 8.5)
        elif reason == 'high_nitrogen':
            n = rng.uniform(50.0, 140.0)
        elif reason == 'recent_fert':
            days_fert = rng.integers(0, 6)
            accum_fert = float(rng.choice([35.0, 40.0, 65.0, 70.0, 100.0]))

        p = rng.uniform(5, 70)
        k = rng.uniform(15, 90)
        temp = rng.uniform(19.0, 34.0)
        hum = rng.uniform(55.0, 98.0)
        ts = pd.to_datetime('2026-08-09') + pd.Timedelta(days=int(hst)-1, hours=int(rng.integers(0, 24)))
        
        rows.append({
            'timestamp': ts,
            'demplot_id': demplot_id,
            'crop_name': crop_name,
            'hst': hst,
            'soil_moisture': round(moisture, 2),
            'soil_ph': round(ph, 2),
            'soil_n': round(n, 2),
            'soil_p': round(p, 2),
            'soil_k': round(k, 2),
            'temperature': round(temp, 2),
            'humidity': round(hum, 2),
            'days_since_last_fert': days_fert,
            'accum_fert_7d': accum_fert
        })
        
    return pd.DataFrame(rows)

def merge_and_export_dataset(df_real, output_path):
    print("[4/5] Membangkitkan Data Sintetis (*Physically-Guided*)...")
    # Generate 800 baris sintetis per demplot (total 2.400 baris)
    synth0 = generate_demplot_synthetic(0, 'Bunga Pacah', max_hst=70, seed=42)
    synth1 = generate_demplot_synthetic(1, 'Sayuran Hijau', max_hst=45, seed=43)
    synth2 = generate_demplot_synthetic(2, 'Cabai', max_hst=90, seed=44)
    
    df_synthetic = pd.concat([synth0, synth1, synth2], ignore_index=True)
    
    # Gabungkan real data dan synthetic
    print("[5/5] Melakukan Pelabelan Ground Truth dan Ekspor...")
    df_merged = pd.concat([df_real, df_synthetic], ignore_index=True)
    
    # Urutkan secara temporal
    df_merged = df_merged.sort_values(by='timestamp').reset_index(drop=True)
    
    # Pelabelan target (Target Fertilizer Grams)
    df_merged['target_fertilizer_grams'] = df_merged.apply(
        lambda r: compute_ground_truth(r, add_noise=True), axis=1
    )
    
    # Memastikan format skema final
    final_cols = [
        'timestamp', 'demplot_id', 'crop_name', 'hst', 'soil_moisture', 'soil_ph', 
        'soil_n', 'soil_p', 'soil_k', 'temperature', 'humidity', 
        'days_since_last_fert', 'accum_fert_7d', 'target_fertilizer_grams'
    ]
    df_merged = df_merged[final_cols]
    
    # Ekspor ke file CSV
    df_merged.to_csv(output_path, index=False)
    
    return df_merged

if __name__ == "__main__":
    print("="*60)
    print("🌾 AGRI-MOTION: DATA ENGINEERING & SYNTHETIC DATASET GENERATOR")
    print("="*60)
    
    # Path setup
    telemetry_path = 'data/telemetry_agrimotion_35hst.csv'
    output_path = 'data/dataset_dss_agrimotion.csv'
    
    # Pipeline execution
    df_clean = load_and_clean_telemetry(telemetry_path)
    df_hourly = aggregate_hourly(df_clean)
    compute_baseline_statistics(df_hourly)
    
    df_final = merge_and_export_dataset(df_hourly, output_path)
    
    # Laporan Verifikasi Kesimbangan
    print("✅ Pipeline Selesai! Laporan Keseimbangan Dataset:")
    print(f"Total Baris Data: {len(df_final)} baris")
    
    print("\n[Ringkasan per Demplot]")
    demplot_report = df_final.groupby(['demplot_id', 'crop_name']).size().reset_index(name='Total Baris')
    print(demplot_report.to_string(index=False))
    
    print("\n[Distribusi Target Ground Truth (0 vs Dosis Aktif)]")
    for d_id, group in df_final.groupby('demplot_id'):
        crop = group['crop_name'].iloc[0]
        n_zero = (group['target_fertilizer_grams'] == 0.0).sum()
        n_active = (group['target_fertilizer_grams'] > 0.0).sum()
        total = len(group)
        print(f"- Demplot {d_id} ({crop:15s}): Dosis 0g = {n_zero} ({n_zero/total*100:.1f}%), "
              f"Dosis Aktif = {n_active} ({n_active/total*100:.1f}%)")
    
    total_zero = (df_final['target_fertilizer_grams'] == 0.0).sum()
    total_active = (df_final['target_fertilizer_grams'] > 0.0).sum()
    print(f"\nKeseluruhan: Dosis 0g = {total_zero} ({total_zero/len(df_final)*100:.1f}%), "
          f"Dosis Aktif = {total_active} ({total_active/len(df_final)*100:.1f}%)")
    print("="*60)
