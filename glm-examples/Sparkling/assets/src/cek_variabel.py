import scipy.io

nc = scipy.io.netcdf_file(r'output/output.nc', 'r', mmap=False)

print(f"{'Nama Variabel':<22} | {'Bentuk/Dimensi':<18} | {'Satuan':<12} | {'Deskripsi'}")
print("-" * 75)

for nama, var in nc.variables.items():
    # Ambil metadata unit dan keterangan jika ada
    unit = getattr(var, 'units', b'').decode('utf-8', errors='ignore') if hasattr(var, 'units') else ''
    deskripsi = getattr(var, 'long_name', b'').decode('utf-8', errors='ignore') if hasattr(var, 'long_name') else ''
    print(f"{nama:<22} | {str(var.shape):<18} | {unit:<12} | {deskripsi}")