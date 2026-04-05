import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 1. Membaca Data
df = pd.read_csv('data.csv')

# Tampilkan dataset di terminal agar bisa diperiksa
print("---  5 Data Teratas Dataset ---")
print(df.head())
print("-" * 30)

# 2. Pembersihan Data
# Mengambil tahun awal saja (contoh: 2018/2019 menjadi 2018)
df['tahun_int'] = df['tahun_ajaran'].str.split('/').str[0].astype(int)
df_jabar = df.groupby('tahun_int')['jumlah_guru'].sum().reset_index()

print("--- Data Agregasi Per Tahun ---")
print(df_jabar)
print("-" * 30)

# 3. Membuat Visualisasi Tren (Figure 1)
plt.figure(figsize=(10, 6))
sns.regplot(x='tahun_int', y='jumlah_guru', data=df_jabar, 
            scatter_kws={"color": "blue"}, line_kws={"color": "red"})

plt.title('Jumlah Guru Sekolah Dasar (SD) Berdasarkan Kabupaten/Kota di Jawa Barat\ndari 2015/2016 - 2024/2025', 
          fontweight='bold')
plt.xlabel('Tahun Ajaran')
plt.ylabel('Total Guru')
plt.grid(True, linestyle='--', alpha=0.6)

# Menyimpan grafik 
if not os.path.exists('static/img'):
    os.makedirs('static/img')
plt.savefig('static/img/grafik_tren.png')

print("Menampilkan Figure 1... (Tutup jendela grafik untuk melanjutkan ke proses simpan model)")
plt.show() # Memunculkan jendela pop-up interaktif
plt.close()

# 4. Pelatihan Model Regresi Linear
X = df_jabar[['tahun_int']]
y = df_jabar['jumlah_guru']
model = LinearRegression()
model.fit(X, y)

# 5. Menyimpan Hasil Pelatihan
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print(f"Training Selesai. Akurasi (R2): {r2_score(y, model.predict(X))}")