import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import os
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# --- KONFIGURASI PATH ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
FILE_CSV = os.path.join(BASE_DIR, 'data.csv')
IMG_DIR = os.path.join(BASE_DIR, 'static', 'img')

# Pastikan folder image tersedia
if not os.path.exists(IMG_DIR):
    os.makedirs(IMG_DIR)

def ambil_data():
    if not os.path.exists(FILE_CSV):
        return pd.DataFrame(), []
    
    try:
        df = pd.read_csv(FILE_CSV)
        # Pastikan kolom sesuai dengan dataset kamu
        if 'tahun_ajaran' in df.columns and 'nama_kabupaten_kota' in df.columns:
            # Mengambil tahun awal (misal 2024/2025 jadi 2024)
            df['tahun_int'] = df['tahun_ajaran'].str.split('/').str[0].astype(int)
            daftar_kota = sorted(df['nama_kabupaten_kota'].unique().tolist())
            return df, daftar_kota
        return pd.DataFrame(), []
    except Exception as e:
        print(f"Gagal membaca CSV: {e}")
        return pd.DataFrame(), []

@app.route('/')
def home():
    df, daftar_kota = ambil_data()
    return render_template('index.html', daftar_kota=daftar_kota)

@app.route('/upload', methods=['POST'])
def upload():
    # Di PythonAnywhere, fitur ini akan menyimpan file secara permanen
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file and file.filename != '':
        file.save(FILE_CSV)
    return redirect(url_for('home'))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        wilayah = request.form.get('wilayah')
        tahun_target = int(request.form.get('tahun'))
        df, daftar_kota = ambil_data()

        if df.empty:
            return "Data CSV kosong atau tidak ditemukan. Silakan upload data.csv."

        # Filter Data berdasarkan wilayah
        if wilayah == "Total Jawa Barat":
            df_res = df.groupby('tahun_int')['jumlah_guru'].sum().reset_index()
        else:
            df_res = df[df['nama_kabupaten_kota'] == wilayah].groupby('tahun_int')['jumlah_guru'].sum().reset_index()

        if df_res.empty:
            return f"Data untuk wilayah {wilayah} tidak tersedia."

        # Pelatihan Model Linear Regression (Dynamic Training)
        X = df_res[['tahun_int']]
        y = df_res['jumlah_guru']
        model = LinearRegression().fit(X, y)
        
        # Proses Prediksi
        X_pred = pd.DataFrame([[tahun_target]], columns=['tahun_int'])
        prediksi = model.predict(X_pred)[0]

        # Pembuatan Grafik Tren
        plt.figure(figsize=(10, 5))
        sns.regplot(x='tahun_int', y='jumlah_guru', data=df_res, color='#3498db', line_kws={"color": "#e74c3c"})
        plt.title(f"Tren Jumlah Guru SD: {wilayah}", fontweight='bold')
        plt.xlabel("Tahun")
        plt.ylabel("Total Guru")
        plt.grid(True, linestyle='--', alpha=0.6)
        
        # Simpan grafik sebagai file fisik
        grafik_path = os.path.join(IMG_DIR, 'grafik_tren.png')
        plt.savefig(grafik_path)
        plt.close()

        return render_template('index.html', 
                               daftar_kota=daftar_kota,
                               teks_hasil=f"Estimasi Guru SD di {wilayah} Tahun {tahun_target}: {int(prediksi):,} Orang",
                               wilayah_sekarang=wilayah,
                               data_tabel=df_res.to_dict(orient='records'),
                               ada_hasil=True)
    except Exception as e:
        return f"Terjadi kesalahan pada sistem: {e}"

# Bagian ini penting untuk PythonAnywhere
if __name__ == "__main__":
    app.run(debug=True)