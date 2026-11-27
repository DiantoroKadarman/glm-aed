import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import datetime
import os
import subprocess
import shutil
import re
import copy
from pathlib import Path

def find_glm_exe() -> str:
    system_path = shutil.which("glm.exe")
    if system_path:
        return system_path

    script_dir = Path(__file__).resolve().parent
    home_dir = Path.home()

    for current_dir in [script_dir, *script_dir.parents]:
        if current_dir == home_dir or current_dir == current_dir.parent:
            break
        for exe_path in current_dir.rglob("glm.exe"):
            return str(exe_path)

    raise FileNotFoundError("File glm.exe tidak ditemukan di sekitar folder proyek.")

# 1. Pastikan simulasi terbaru sudah dijalankan
glm_exe = find_glm_exe()
print(f"GLM executable ditemukan: {glm_exe}")

print("Memeriksa data simulasi...")
if not os.path.exists('output/output.nc'):
    print("Menjalankan GLM terlebih dahulu...")
    subprocess.run([glm_exe], check=True)
else:
    print("Data simulasi ditemukan.")

nc = scipy.io.netcdf_file(r'output/output.nc', 'r', mmap=False)

# 2. Ekstrak Data & Bersihkan Nilai Padding NetCDF (Fill Values)
raw_lake_level = nc.variables['lake_level'][:].flatten()
valid_idx = np.where(raw_lake_level < 1e10)[0]
n_steps = len(valid_idx)

if n_steps == 0:
    raise ValueError("Tidak ada data simulasi valid yang ditemukan di output.nc.")

lake_level = raw_lake_level[valid_idx]
NS = nc.variables['NS'][valid_idx]
z = nc.variables['z'][valid_idx]
temp = nc.variables['temp'][valid_idx]
surface_temp = nc.variables['surface_temp'][:].flatten()[valid_idx]

# 3. Deteksi Dinamis Tanggal Mulai dari Metadata NetCDF
time_units = getattr(nc.variables['time'], 'units', b'').decode('utf-8', errors='ignore')
match_date = re.search(r'(\d{4}-\d{2}-\d{2})', time_units)
if match_date:
    start_date = datetime.datetime.strptime(match_date.group(1), '%Y-%m-%d').date()
else:
    start_date = datetime.date(2011, 7, 1)

raw_time = nc.variables['time'][:].flatten()[valid_idx]
dates = [start_date + datetime.timedelta(hours=float(t)) for t in raw_time]

# 4. Interpolasi Kolom Air dengan Dasar Danau Naik-Turun (Masking NaN)
max_depth = float(np.nanmax(lake_level))
grid_depths = np.linspace(0, max_depth, 120)
grid_temp = np.full((len(grid_depths), n_steps), np.nan)

bottom_temp = []
for d in range(n_steps):
    n = int(NS[d])
    elevs = z[d, :n, 0, 0]
    depth_from_surface = lake_level[d] - elevs
    sort_idx = np.argsort(depth_from_surface)
    d_sorted = depth_from_surface[sort_idx]
    t_sorted = temp[d, :n, 0, 0][sort_idx]
    bottom_temp.append(t_sorted[-1])

    # Interpolasi temperatur air
    t_interp = np.interp(grid_depths, d_sorted, t_sorted)
    
    # Masking: Jika kedalaman melebihi level air hari tersebut, jadikan NaN agar dasar bergelombang
    t_interp[grid_depths > lake_level[d]] = np.nan
    grid_temp[:, d] = t_interp

bottom_temp = np.array(bottom_temp)

# 5. Pengaturan Visualisasi Sesuai Standar Resmi glmtools (col_lim 0 - 30)
lake_name = Path.cwd().name
min_depth = float(np.nanmin(lake_level))

plt.style.use('default')
fig = plt.figure(figsize=(11.5, 6.8), layout='constrained', facecolor='white')
fig.canvas.manager.set_window_title(f'GLM Thermal Dynamics - {lake_name}')

gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1])
ax_heat = fig.add_subplot(gs[0])
ax_line = fig.add_subplot(gs[1], sharex=ax_heat)

# Colormap cerah standar limnologi (turbo/jet) dengan batas 0 - 30 C
cmap = copy.copy(plt.get_cmap('turbo'))
cmap.set_bad(color='#f1f5f9')  # Warna abu-abu terang netral untuk dasar danau di luar kolom air

display_temp = np.full_like(grid_temp, np.nan)

# A. Heatmap Kontur dengan Dasar Bergelombang (Batas air terbentuk otomatis dari masking NaN)
im = ax_heat.imshow(display_temp, aspect='auto', cmap=cmap, vmin=0.0, vmax=30.0,
                    extent=[0, n_steps, max_depth, 0], interpolation='bilinear')
cbar = fig.colorbar(im, ax=ax_heat, pad=0.02)
cbar.set_label('Suhu Air (C)', fontsize=10, fontweight='bold', color='black')

cursor_heat = ax_heat.axvline(0, color='#0f172a', linestyle='--', linewidth=1.5, alpha=0.8)
cursor_line = ax_line.axvline(0, color='#0f172a', linestyle='--', linewidth=1.5, alpha=0.8)

ax_heat.set_ylabel('Kedalaman (m)', fontsize=11, fontweight='bold')
title_text = ax_heat.set_title('Memulai Simulasi...', fontsize=12, fontweight='bold', pad=10, color='#0f172a')
ax_heat.set_xlim(0, n_steps)
ax_heat.set_ylim(max_depth + 0.2, 0)  # 0 m di atas (permukaan), dasar danau di bawah
ax_heat.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')

# B. Grafik Garis Time-series (Bawah: Suhu Permukaan vs Suhu Dasar)
line_surf, = ax_line.plot([], [], color='#dc2626', linewidth=2, label='Suhu Permukaan')
line_bot, = ax_line.plot([], [], color='#2563eb', linewidth=2, linestyle='--', label='Suhu Dasar')

# Sumbu kanan untuk tinggi muka air aktual (kedalaman danau)
ax_level = ax_line.twinx()
line_level, = ax_level.plot([], [], color='#059669', linewidth=1.5, linestyle=':', label='Level Kedalaman Air (m)')
ax_level.set_ylabel('Kedalaman Air (m)', color='#059669', fontsize=10, fontweight='bold')
ax_level.set_ylim(max(0.0, min_depth - 1.0), max_depth + 1.0)

ax_line.set_xlim(0, n_steps)
ax_line.set_ylim(-1, 31)
ax_line.set_ylabel('Suhu Air (C)', fontsize=11, fontweight='bold')
ax_line.set_xlabel('Langkah Simulasi (Time Steps)', fontsize=11, fontweight='bold')
ax_line.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')

# Gabungkan legenda garis bawah
lines_1, labels_1 = ax_line.get_legend_handles_labels()
lines_2, labels_2 = ax_level.get_legend_handles_labels()
ax_line.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right', framealpha=0.85, fontsize=9)

# 6. Fungsi Update Animasi Real-time (Durasi total ~5 detik)
TOTAL_FRAMES = 80  # Jumlah frame agar animasi pas ~5 detik dan tidak lama menunggu
step = max(1, n_steps // TOTAL_FRAMES)
def update(frame):
    current_idx = min(frame * step, n_steps - 1)
    
    # 1. Update data heatmap
    display_temp[:, :current_idx+1] = grid_temp[:, :current_idx+1]
    im.set_data(display_temp)
    
    # 2. Update kursor waktu
    cursor_heat.set_xdata([current_idx, current_idx])
    cursor_line.set_xdata([current_idx, current_idx])
    
    # 3. Update time series garis suhu dan kedalaman
    steps_arr = np.arange(current_idx + 1)
    line_surf.set_data(steps_arr, surface_temp[:current_idx+1])
    line_bot.set_data(steps_arr, bottom_temp[:current_idx+1])
    line_level.set_data(steps_arr, lake_level[:current_idx+1])
    
    cur_date = dates[current_idx]
    title_text.set_text(f"{lake_name} - {cur_date.strftime('%d %b %Y')}")
    
    return im, cursor_heat, cursor_line, line_surf, line_bot, line_level, title_text

total_frames = (n_steps // step) + 1
ani = FuncAnimation(fig, update, frames=total_frames, interval=20, blit=False, repeat=False)

print(f"Visualisasi {lake_name} siap (Kedalaman: {lake_level.min():.2f}m - {lake_level.max():.2f}m, {n_steps} langkah). Menampilkan grafik...")
plt.show()