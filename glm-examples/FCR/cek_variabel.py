import scipy.io
import os
from pathlib import Path

# Path file output.nc di folder Woods
nc_path = Path(__file__).resolve().parent / "output" / "output.nc"

if not nc_path.exists():
    print(f"File tidak ditemukan di: {nc_path}")
    exit(1)

nc = scipy.io.netcdf_file(str(nc_path), 'r', mmap=False)

print(f"Membaca file: {nc_path.name}")
print(f"Total Variabel: {len(nc.variables)}")
print("=" * 85)
print(f"{'No':<4} | {'Nama Variabel':<24} | {'Dimensi (Shape)':<18} | {'Satuan':<10} | Deskripsi")
print("-" * 85)

for idx, (nama, var) in enumerate(nc.variables.items(), start=1):
    unit = getattr(var, 'units', b'').decode('utf-8', errors='ignore') if hasattr(var, 'units') else ''
    deskripsi = getattr(var, 'long_name', b'').decode('utf-8', errors='ignore') if hasattr(var, 'long_name') else ''
    if not deskripsi and hasattr(var, 'standard_name'):
        deskripsi = getattr(var, 'standard_name', b'').decode('utf-8', errors='ignore')
    
    print(f"{idx:<4} | {nama:<24} | {str(var.shape):<18} | {unit:<10} | {deskripsi}")

print("=" * 85)
nc.close()
