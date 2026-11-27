import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import datetime

print(" Membaca data simulasi dari output/output.nc...")
nc_path = r'output/output.nc'
nc = scipy.io.netcdf_file(nc_path, 'r', mmap=False)

# 1. Ekstrak Data Dimensi & Waktu
n_days = nc.variables['time'].shape[0]
NS = nc.variables['NS'][:]           # Jumlah lapisan dinamis tiap hari
z = nc.variables['z'][:]             # Elevasi tiap lapisan dari dasar (meter)
temp = nc.variables['temp'][:]       # Matriks suhu di tiap lapisan
lake_level = nc.variables['lake_level'][:].flatten()  # Tinggi muka air
surface_temp = nc.variables['surface_temp'][:].flatten()
ice_thickness = nc.variables['blue_ice_thickness'][:].flatten()

# Format tanggal riil simulasi (mulai 15 April 1980)
start_date = datetime.date(1980, 4, 15)
dates = [start_date + datetime.timedelta(days=i) for i in range(n_days)]

# 2. Interpolasi Layer Dinamis GLM ke Grid Kedalaman Reguler (0 s/d 18 meter)
# Ini teknik standar untuk menghasilkan heatmap kontur yang mulus
max_depth = 18.0
grid_depths = np.linspace(0, max_depth, 120)  # 0 meter = permukaan, 18 meter = dasar
grid_temp = np.zeros((len(grid_depths), n_days))

bottom_temp = []
for d in range(n_days):
    n = NS[d]
    elevs = z[d, :n, 0, 0]
    # Konversi elevasi menjadi kedalaman dari permukaan air
    depth_from_surface = lake_level[d] - elevs
    
    # Urutkan dari permukaan ke dasar
    sort_idx = np.argsort(depth_from_surface)
    d_sorted = depth_from_surface[sort_idx]
    t_sorted = temp[d, :n, 0, 0][sort_idx]
    
    # Catat suhu dasar terdalam
    bottom_temp.append(t_sorted[-1])
    
    # Interpolasi ke grid kedalaman reguler
    grid_temp[:, d] = np.interp(grid_depths, d_sorted, t_sorted)

# 3. Membuat Visualisasi Dashboard 2 Panel
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={'height_ratios': [2.5, 1]})

# === PANEL ATAS: HEATMAP KONTUR STRATIFIKASI SUHU VERTIKAL ===
levels = np.linspace(0, 26, 53)  # Kontur suhu dari 0°C s/d 26°C tiap 0.5°C
cf = ax1.contourf(dates, grid_depths, grid_temp, levels=levels, cmap='Spectral_r', extend='both')

# Tambahkan garis kontur tipis (Isotherm) dengan label derajat suhu
clines = ax1.contour(dates, grid_depths, grid_temp, levels=[4, 8, 12, 16, 20, 24], colors='black', linewidths=0.6, alpha=0.6)
ax1.clabel(clines, inline=True, fmt='%1.0f°C', fontsize=9)

# Balikkan sumbu Y agar 0 meter (permukaan) ada di atas, dan 18 meter (dasar) di bawah
ax1.invert_yaxis()
ax1.set_ylabel('Kedalaman Danau (meter)', fontsize=11, fontweight='bold')
ax1.set_title('PROFIL HIDRODINAMIKA & STRATIFIKASI SUHU DANAU (GLM MODEL)\nDanau Sparkling (Wisconsin, USA) - Simulasi 2 Tahun Penuh', fontsize=13, fontweight='bold', pad=12)

# Colorbar suhu
cbar = plt.colorbar(cf, ax=ax1, pad=0.02)
cbar.set_label('Suhu Air (°C)', fontsize=11, fontweight='bold')

# === PANEL BAWAH: DINAMIKA SUHU PERMUKAAN VS DASAR & PEMBENTUKAN ES ===
ax2.plot(dates, surface_temp, color='#d62728', linewidth=1.8, label='Suhu Permukaan (Epilimnion)')
ax2.plot(dates, bottom_temp, color='#1f77b4', linewidth=1.8, linestyle='--', label='Suhu Dasar (Hypolimnion)')

# Highlight area jika danau membeku tertutup es di musim dingin
ax2_ice = ax2.twinx()
ax2_ice.fill_between(dates, 0, ice_thickness, color='skyblue', alpha=0.35, label='Ketebalan Es Danau (m)')
ax2_ice.set_ylabel('Tebal Es (meter)', color='steelblue', fontsize=10)
ax2_ice.set_ylim(0, 1.2)
ax2_ice.tick_params(axis='y', labelcolor='steelblue')

ax2.set_ylabel('Suhu Air (°C)', fontsize=11, fontweight='bold')
ax2.set_xlabel('Tanggal Simulasi (Tahun 1980 - 1982)', fontsize=11, fontweight='bold')
ax2.grid(True, linestyle=':', alpha=0.6)

# Gabungkan legenda panel bawah
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_ice.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', framealpha=0.9)

plt.tight_layout()
output_image = 'dashboard_stratifikasi_suhu.png'
plt.savefig(output_image, dpi=200)
print(f" Sukses! Gambar visualisasi tersimpan di: {output_image}")
plt.show()