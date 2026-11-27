import atexit
import glob
import hashlib
import os
import re
import tempfile
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.io import netcdf_file

FILL_THRESHOLD = 1e30


def decode_attr(val: Any) -> str:
    """Decode NetCDF attribute values safely to string."""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip()
    if isinstance(val, np.ndarray):
        return str(val.tolist())
    return str(val).strip()


def parse_glm_time(time_vals: np.ndarray, units_str: str) -> pd.DatetimeIndex:
    """Parse CF-style time units (e.g. 'hours since 2011-07-01 00:00:00') into DatetimeIndex."""
    clean_vals = np.array(time_vals, dtype=float)
    clean_vals[np.abs(clean_vals) > FILL_THRESHOLD] = np.nan

    match = re.match(
        r"^\s*(seconds?|minutes?|hours?|days?)\s+since\s+(.+?)\s*$",
        units_str,
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError(f"Format atribut units waktu tidak dikenali: '{units_str}'")

    unit_raw = match.group(1).lower()
    origin_str = match.group(2)

    unit_map = {
        "second": "s",
        "seconds": "s",
        "minute": "m",
        "minutes": "m",
        "hour": "h",
        "hours": "h",
        "day": "D",
        "days": "D",
    }
    pd_unit = unit_map[unit_raw]
    origin = pd.Timestamp(origin_str)
    dt_index = origin + pd.to_timedelta(clean_vals, unit=pd_unit)
    return pd.DatetimeIndex(dt_index)


def clean_fill_values(arr: np.ndarray) -> np.ndarray:
    """Replace GLM fill values (> 1e30 or < -1e30) with np.nan."""
    out = np.array(arr, dtype=float)
    out[np.abs(out) > FILL_THRESHOLD] = np.nan
    return out


def classify_variables(nc: netcdf_file) -> Dict[str, List[str]]:
    """Automatically classify NetCDF variables into 2D, 1D, zone, and metadata."""
    vars_2d: List[str] = []
    vars_1d: List[str] = []
    vars_zone: List[str] = []

    for name, var in nc.variables.items():
        dims = var.dimensions
        if "nzones" in dims and "time" in dims:
            vars_zone.append(name)
        elif (
            len(dims) == 4
            and dims[0] == "time"
            and dims[2] == "lat"
            and dims[3] == "lon"
            and dims[1] != "nzones"
            and name != "z"
        ):
            vars_2d.append(name)
        elif name not in ("time", "NS", "surface_layer") and (
            dims == ("time", "lat", "lon") or dims == ("time",)
        ):
            vars_1d.append(name)

    return {
        "2d": sorted(vars_2d),
        "1d": sorted(vars_1d),
        "zone": sorted(vars_zone),
    }


def build_variable_catalog(nc: netcdf_file, classes: Dict[str, List[str]]) -> pd.DataFrame:
    """Build a metadata DataFrame of all variables in the NetCDF file."""
    set_2d = set(classes["2d"])
    set_1d = set(classes["1d"])
    set_zone = set(classes["zone"])

    rows = []
    for name, var in nc.variables.items():
        if name in set_2d:
            kategori = "2D Profil Kedalaman"
        elif name in set_1d:
            kategori = "1D Time-Series"
        elif name in set_zone:
            kategori = "Zona Sedimen (nzones)"
        else:
            kategori = "Koordinat / Sistem"

        attrs = getattr(var, "_attributes", {})
        units = decode_attr(attrs.get("units", "-"))
        long_name = decode_attr(attrs.get("long_name", "-"))
        rows.append(
            {
                "Variabel": name,
                "Kategori": kategori,
                "Dimensi": ", ".join(var.dimensions),
                "Shape": str(var.shape),
                "Satuan (units)": units,
                "Deskripsi (long_name)": long_name,
            }
        )
    return pd.DataFrame(rows)


def compute_depths_and_surface(z_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert GLM Lagrangian height z (from bottom) to depth from water surface (0 m at surface).
    Returns (depths_2d, surface_heights_1d) with shapes (n_time, n_z) and (n_time,).
    """
    z_clean = clean_fill_values(z_raw)
    if z_clean.ndim == 4:
        z_2d = z_clean[:, :, 0, 0]
    elif z_clean.ndim == 2:
        z_2d = z_clean
    else:
        raise ValueError(f"Dimensi variabel 'z' tidak didukung: {z_clean.shape}")

    with np.errstate(all="ignore"):
        surface_heights = np.nanmax(z_2d, axis=1)

    depths = surface_heights[:, None] - z_2d
    depths[depths < 0] = np.nan
    return depths, surface_heights


def interpolate_2d_to_depth_grid(
    values_raw: np.ndarray,
    depths_2d: np.ndarray,
    time_mask: np.ndarray,
    n_depth_bins: int = 120,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolate Lagrangian 2D variable (time, z, lat, lon) onto a uniform depth grid (0 to max_depth).
    Automatically trims trailing depth bands with negligible coverage (<0.5% of timesteps, e.g. spinup spikes)
    so the heatmap has no empty bottom space. Returns (grid_depth_by_time, depth_axis).
    """
    vals = clean_fill_values(values_raw)
    if vals.ndim == 4:
        vals_2d = vals[time_mask, :, 0, 0]
    else:
        vals_2d = vals[time_mask, :]

    d_sub = depths_2d[time_mask, :]
    valid_mask = np.isfinite(d_sub) & np.isfinite(vals_2d)
    if not np.any(valid_mask):
        return np.full((n_depth_bins, vals_2d.shape[0]), np.nan), np.linspace(0.0, 1.0, n_depth_bins)

    with np.errstate(all="ignore"):
        per_t_max = np.nanmax(np.where(valid_mask, d_sub, np.nan), axis=1)
    finite_t_max = per_t_max[np.isfinite(per_t_max)]

    raw_max_depth = float(np.max(finite_t_max))
    if len(finite_t_max) >= 20:
        # Exclude rare spinup/outlier depth spikes (<0.5% of timesteps)
        p995_depth = float(np.percentile(finite_t_max, 99.5))
        max_depth = p995_depth if raw_max_depth > p995_depth * 1.15 else raw_max_depth
    else:
        max_depth = raw_max_depth

    if max_depth <= 0:
        max_depth = 1.0

    depth_grid = np.linspace(0.0, max_depth, n_depth_bins)
    n_t = vals_2d.shape[0]
    out = np.full((n_depth_bins, n_t), np.nan, dtype=float)

    for i in range(n_t):
        d_row = d_sub[i]
        v_row = vals_2d[i]
        valid = np.isfinite(d_row) & np.isfinite(v_row)
        if np.sum(valid) < 2:
            continue
        d_valid = d_row[valid]
        v_valid = v_row[valid]

        order = np.argsort(d_valid)
        d_sorted = d_valid[order]
        v_sorted = v_valid[order]

        uniq_d, uniq_idx = np.unique(d_sorted, return_index=True)
        uniq_v = v_sorted[uniq_idx]
        if len(uniq_d) < 2:
            continue

        d_min, d_max = uniq_d[0], uniq_d[-1]
        in_range = (depth_grid >= d_min) & (depth_grid <= d_max)
        surface_fill = (depth_grid >= 0.0) & (depth_grid < d_min)
        if np.any(in_range):
            out[in_range, i] = np.interp(depth_grid[in_range], uniq_d, uniq_v)
        if np.any(surface_fill):
            out[surface_fill, i] = uniq_v[0]

    return out, depth_grid


def extract_lake_name(nc_path: str) -> Optional[str]:
    """Read lake_name from sibling glm3.nml (&morphometry) if available."""
    nc_p = Path(nc_path)
    candidates = [
        nc_p.parent.parent / "glm3.nml",
        nc_p.parent / "glm3.nml",
    ]
    for nml_path in candidates:
        if nml_path.is_file():
            try:
                text = nml_path.read_text(encoding="utf-8", errors="ignore")
                match = re.search(
                    r"lake_name\s*=\s*['\"]([^'\"]+)['\"]",
                    text,
                    flags=re.IGNORECASE,
                )
                if match:
                    return match.group(1).strip()
            except OSError:
                pass
    return None


def discover_example_files() -> Dict[str, str]:
    """Discover glm-examples/*/output/output.nc relative to workspace or app directory."""
    candidates = [
        Path.cwd() / "glm-examples",
        Path(__file__).resolve().parent.parent / "glm-examples",
    ]
    found: Dict[str, str] = {}
    for base in candidates:
        if base.exists():
            for p in sorted(glob.glob(str(base / "*" / "output" / "output.nc"))):
                folder_name = Path(p).parent.parent.name
                nml_lake = extract_lake_name(p)
                label = f"{nml_lake} ({folder_name})" if nml_lake and nml_lake != folder_name else folder_name
                found[label] = p
            if found:
                break
    return found


def _safe_remove_file(path: Optional[str]) -> None:
    """Silently remove a temporary file if it exists."""
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


class TempUploadTracker:
    """Tracks a temporary uploaded file and deletes it when garbage-collected or on exit."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._finalizer = weakref.finalize(self, _safe_remove_file, path)
        atexit.register(_safe_remove_file, path)

    def cleanup(self) -> None:
        self._finalizer()


def cleanup_session_temp_file() -> None:
    """Delete any temporary NetCDF file stored in the current Streamlit session."""
    tracker = st.session_state.pop("_temp_upload_tracker", None)
    if tracker is not None:
        tracker.cleanup()
    st.session_state.pop("_temp_upload_sig", None)
    st.session_state.pop("_temp_upload_path", None)


def persist_upload_temporarily(uploaded_file: Any) -> str:
    """
    Stream an uploaded file in 8 MB chunks to an OS temporary file for the active session.
    Avoids duplicating multi-GB files in RAM and cleans up automatically when replaced or closed.
    """
    sig = f"{uploaded_file.name}:{uploaded_file.size}"
    existing_path = st.session_state.get("_temp_upload_path")
    if st.session_state.get("_temp_upload_sig") == sig and existing_path and os.path.exists(existing_path):
        return existing_path

    cleanup_session_temp_file()

    tmp = tempfile.NamedTemporaryFile(prefix="glm_upload_", suffix=".nc", delete=False)
    try:
        uploaded_file.seek(0)
        chunk_size = 8 * 1024 * 1024
        while True:
            chunk = uploaded_file.read(chunk_size)
            if not chunk:
                break
            tmp.write(chunk)
    finally:
        tmp.close()

    st.session_state["_temp_upload_sig"] = sig
    st.session_state["_temp_upload_path"] = tmp.name
    st.session_state["_temp_upload_tracker"] = TempUploadTracker(tmp.name)
    return tmp.name


@st.cache_data(show_spinner="Membaca metadata NetCDF...", max_entries=3, ttl=1800)
def load_glm_metadata(file_path: str, file_sig: str) -> Dict[str, Any]:
    """
    Load only metadata, time axis, and z-depths from a GLM-AED output.nc file.
    Uses mmap=True and copies only required arrays so 1 GB+ files don't exhaust RAM.
    """
    with netcdf_file(file_path, mmap=True) as nc:
        if "time" not in nc.variables:
            raise ValueError("Variabel 'time' tidak ditemukan di dalam file NetCDF.")
        time_var = nc.variables["time"]
        time_units = decode_attr(getattr(time_var, "_attributes", {}).get("units", ""))
        time_index = parse_glm_time(np.array(time_var.data, dtype=float), time_units)

        classes = classify_variables(nc)
        catalog_df = build_variable_catalog(nc, classes)

        depths_2d = None
        surface_heights = None
        if "z" in nc.variables:
            z_arr = np.array(nc.variables["z"].data, dtype=float)
            depths_2d, surface_heights = compute_depths_and_surface(z_arr)

        var_attrs: Dict[str, Dict[str, str]] = {}
        target_vars = set(classes["2d"] + classes["1d"] + classes["zone"])
        for name in target_vars:
            v = nc.variables[name]
            attrs = getattr(v, "_attributes", {})
            var_attrs[name] = {
                "units": decode_attr(attrs.get("units", "-")),
                "long_name": decode_attr(attrs.get("long_name", name)),
            }

        max_depth = (
            float(np.nanmax(depths_2d))
            if depths_2d is not None and np.any(np.isfinite(depths_2d))
            else 0.0
        )

    lake_name = extract_lake_name(file_path)

    return {
        "time": time_index,
        "classes": classes,
        "catalog": catalog_df,
        "depths_2d": depths_2d,
        "surface_heights": surface_heights,
        "max_depth": max_depth,
        "var_attrs": var_attrs,
        "lake_name": lake_name,
    }


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def load_variable_array(file_path: str, file_sig: str, var_name: str) -> np.ndarray:
    """Lazy-load a single variable array from NetCDF on demand."""
    with netcdf_file(file_path, mmap=True) as nc:
        raw = np.array(nc.variables[var_name].data, dtype=float)
    return clean_fill_values(raw)


@st.cache_data(show_spinner=False, max_entries=12, ttl=1800)
def get_interpolated_2d_grid(
    file_path: str,
    file_sig: str,
    var_name: str,
    _depths_2d: np.ndarray,
    start_idx: int,
    end_idx: int,
    n_depth_bins: int = 120,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cached wrapper for 2D variable loading and depth-grid interpolation."""
    var_arr = load_variable_array(file_path, file_sig, var_name)
    mask = np.zeros(_depths_2d.shape[0], dtype=bool)
    mask[start_idx : end_idx + 1] = True
    return interpolate_2d_to_depth_grid(var_arr, _depths_2d, mask, n_depth_bins=n_depth_bins)


def main() -> None:
    st.set_page_config(
        page_title="GLM Dashboard",
        layout="wide",
    )

    st.html(
        """
        <style>
            .stMainBlockContainer {
                padding-top: 2.75rem;
                padding-bottom: 0.5rem;
                padding-left: 2rem;
                padding-right: 2rem;
            }
        </style>
        """
    )

    # --- Sidebar ---
    is_cloud = os.path.exists("/mount/src")

    st.sidebar.header("1. Sumber Data")
    uploaded_nc = st.sidebar.file_uploader(
        "Unggah file output.nc",
        type=["nc"],
        key="sidebar_uploader",
        help="File disimpan sementara selama sesi aktif dan otomatis dihapus saat sesi berakhir atau direset.",
    )

    if uploaded_nc is None and st.session_state.get("welcome_uploader") is None and "_temp_upload_path" in st.session_state:
        cleanup_session_temp_file()

    local_path_input = ""
    if not is_cloud:
        local_path_input = st.sidebar.text_input(
            "Atau path lokal file .nc (mode lokal)",
            value="",
            placeholder="mis. D:/simulasi/output.nc",
            help="Opsional: untuk menjalankan di komputer lokal tanpa proses upload.",
        ).strip().strip('"')

    example_files = discover_example_files()
    selected_example_label = None
    if example_files:
        options = ["-- Pilih Contoh Simulasi --"] + list(example_files.keys())
        default_idx = 1 if (uploaded_nc is None and not local_path_input) else 0
        selected_example_label = st.sidebar.selectbox(
            "Quick Load (Contoh Bawaan)",
            options=options,
            index=default_idx,
        )

    active_path: Optional[str] = None
    source_name = ""
    is_temp_upload = False

    welcome_nc = st.session_state.get("welcome_uploader")
    effective_upload = uploaded_nc if uploaded_nc is not None else welcome_nc

    if effective_upload is not None:
        active_path = persist_upload_temporarily(effective_upload)
        source_name = effective_upload.name
        is_temp_upload = True
    elif local_path_input:
        if os.path.isfile(local_path_input):
            active_path = local_path_input
            source_name = Path(local_path_input).name
        else:
            st.sidebar.error(f"File tidak ditemukan: {local_path_input}")
    elif selected_example_label and selected_example_label in example_files:
        active_path = example_files[selected_example_label]
        source_name = Path(active_path).parent.parent.name + " / output.nc"

    if is_temp_upload:
        if st.sidebar.button("Hapus File Sementara & Reset Sesi"):
            cleanup_session_temp_file()
            st.cache_data.clear()
            st.rerun()

    if active_path is None:
        st.title("GLM Dashboard", anchor=False)
        st.caption("Dashboard interaktif untuk analisis dan visualisasi hasil simulasi model danau GLM-AED (`output.nc`).")

        with st.container(border=True):
            st.subheader("Selamat Datang")
            st.markdown(
                "Belum ada data simulasi yang dimuat. Silakan unggah file **`output.nc`** hasil simulasi GLM-AED Anda di bawah ini (atau melalui panel sidebar di sebelah kiri) untuk mulai mengeksplorasi data."
            )
            st.file_uploader(
                "Unggah file output.nc untuk memulai",
                type=["nc"],
                key="welcome_uploader",
                help="File hanya diproses sementara selama sesi aktif.",
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                st.markdown("**Ringkasan Simulasi**")
                st.caption("Menampilkan durasi simulasi, rentang tanggal, kedalaman maksimum danau, serta katalog lengkap variabel NetCDF.")
        with c2:
            with st.container(border=True):
                st.markdown("**Heatmap Profil Kedalaman (2D)**")
                st.caption("Visualisasi interaktif perubahan suhu, oksigen, dan kualitas air terhadap kedalaman dan waktu.")
        with c3:
            with st.container(border=True):
                st.markdown("**Grafik Time-Series & Zona (1D)**")
                st.caption("Analisis tren harian parameter permukaan, meteorologi, dan perbandingan antar zona sedimen.")
        return

    stat = os.stat(active_path)
    file_sig = hashlib.md5(f"{active_path}:{stat.st_size}:{stat.st_mtime}".encode()).hexdigest()
    dataset = load_glm_metadata(active_path, file_sig)

    time_index: pd.DatetimeIndex = dataset["time"]
    classes: Dict[str, List[str]] = dataset["classes"]
    var_attrs: Dict[str, Dict[str, str]] = dataset["var_attrs"]
    depths_2d: Optional[np.ndarray] = dataset["depths_2d"]
    lake_name: Optional[str] = dataset.get("lake_name")

    size_mb = stat.st_size / (1024 * 1024)
    lake_label = f" | Danau: **{lake_name}**" if lake_name else ""
    with st.sidebar.container(border=True):
        st.caption(f"Aktif: **{source_name}** ({size_mb:.1f} MB){lake_label}")

    # 2. Time Filter
    st.sidebar.header("2. Filter Waktu")
    min_dt = time_index.min().to_pydatetime()
    max_dt = time_index.max().to_pydatetime()
    if min_dt < max_dt:
        date_range = st.sidebar.slider(
            "Rentang Tanggal Simulasi",
            min_value=min_dt,
            max_value=max_dt,
            value=(min_dt, max_dt),
            format="YYYY-MM-DD",
        )
    else:
        date_range = (min_dt, max_dt)

    time_mask = (time_index >= pd.Timestamp(date_range[0])) & (
        time_index <= pd.Timestamp(date_range[1])
    )
    filtered_time = time_index[time_mask]

    # 3. Variable Checkboxes with Live Search
    st.sidebar.header("3. Pilihan Variabel")

    def render_live_checkbox_group(
        group_key: str,
        title: str,
        variables: List[str],
        default_selected: List[str],
        placeholder: str,
        expanded: bool = False,
    ) -> List[str]:
        if not variables:
            return []

        state_key = f"selected_vars_{group_key}"
        sig_key = f"selected_sig_{group_key}"
        if st.session_state.get(sig_key) != file_sig:
            st.session_state[sig_key] = file_sig
            st.session_state[state_key] = [v for v in default_selected if v in variables]

        selected_set = set(st.session_state.get(state_key, []))

        def toggle_var(var_name: str, cb_key: str) -> None:
            current = set(st.session_state.get(state_key, []))
            if st.session_state.get(cb_key, False):
                current.add(var_name)
            else:
                current.discard(var_name)
            st.session_state[state_key] = sorted(current)

        with st.sidebar.expander(f"{title} ({len(variables)})", expanded=expanded):
            query = st.text_input(
                f"Cari {title}",
                key=f"search_{group_key}",
                type="search",
                live=True,
                placeholder=placeholder,
                label_visibility="collapsed",
            )
            q_lower = (query or "").strip().lower()
            matched_vars = [v for v in variables if not q_lower or q_lower in v.lower()]
            if not matched_vars:
                st.caption("Tidak ada variabel yang cocok.")
            for v in matched_vars:
                cb_key = f"cb_{group_key}_{v}"
                label = f"{v} ({var_attrs[v]['units']})"
                st.checkbox(
                    label,
                    value=(v in selected_set),
                    key=cb_key,
                    on_change=toggle_var,
                    args=(v, cb_key),
                )

        return [v for v in variables if v in set(st.session_state.get(state_key, []))]

    selected_2d = render_live_checkbox_group(
        group_key="2d",
        title="Variabel Heatmap 2D",
        variables=classes["2d"],
        default_selected=["temp"],
        placeholder="Ketik nama variabel 2D (mis. temp, OXY)...",
        expanded=True,
    )
    selected_1d = render_live_checkbox_group(
        group_key="1d",
        title="Variabel Time-Series 1D",
        variables=classes["1d"],
        default_selected=["wind", "lake_level", "surface_temp"],
        placeholder="Ketik nama variabel 1D (mis. wind, rain)...",
        expanded=False,
    )
    selected_zone = render_live_checkbox_group(
        group_key="zone",
        title="Variabel Zona Sedimen",
        variables=classes["zone"],
        default_selected=[],
        placeholder="Ketik nama variabel zona...",
        expanded=False,
    )

    # 4. Plot Customization
    st.sidebar.header("4. Kustomisasi Plot")
    colorscale = st.sidebar.selectbox(
        "Colorscale Heatmap",
        options=["Turbo", "Viridis", "RdYlBu_r", "YlGnBu"],
        index=0,
    )

    # --- Fixed Header + Tab Switcher (Native Theme) ---
    nav_options = [
        "Ringkasan Simulasi",
        "Heatmap Profil Kedalaman (2D)",
        "Grafik Time-Series & Zona (1D)",
    ]
    with st.container(gap="small"):
        title_text = f"GLM Dashboard — {lake_name}" if lake_name else "GLM Dashboard"
        st.title(title_text, anchor=False)
        st.caption(
            f"{source_name} · {filtered_time.min().strftime('%Y-%m-%d')} s/d {filtered_time.max().strftime('%Y-%m-%d')} ({len(filtered_time)} timestep)"
        )
        active_tab = st.segmented_control(
            "Navigasi",
            options=nav_options,
            default=nav_options[0],
            required=True,
            key="active_tab",
            label_visibility="collapsed",
        )

    # Scrollable Main Content Area (header & tabs above stay fixed)
    with st.container(height=680, border=False):
        # TAB 1: Overview
        if active_tab == nav_options[0]:
            total_days = (time_index.max() - time_index.min()).days
            total_vars = len(classes["2d"]) + len(classes["1d"]) + len(classes["zone"])
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                with st.container(border=True):
                    st.metric("Total Hari Simulasi", f"{total_days} hari", f"{len(time_index)} timestep")
            with c2:
                with st.container(border=True):
                    st.metric(
                        "Rentang Tanggal",
                        time_index.min().strftime("%Y-%m-%d"),
                        f"s/d {time_index.max().strftime('%Y-%m-%d')}",
                    )
            with c3:
                with st.container(border=True):
                    st.metric("Kedalaman Maksimum Danau", f"{dataset['max_depth']:.2f} m")
            with c4:
                with st.container(border=True):
                    st.metric(
                        "Jumlah Variabel Tersedia",
                        f"{total_vars}",
                        f"{len(classes['2d'])} 2D · {len(classes['1d'])} 1D · {len(classes['zone'])} Zona",
                    )

            st.markdown("#### Daftar Seluruh Variabel NetCDF")
            st.dataframe(dataset["catalog"], width="stretch", hide_index=True)

        # TAB 2: 2D Depth-Time Heatmaps (isolated in fragment for faster reruns)
        @st.fragment
        def render_heatmap_tab() -> None:
            if depths_2d is None:
                st.warning("Variabel koordinat vertikal `z` tidak ditemukan pada file ini.")
            elif not selected_2d:
                st.info("Pilih minimal satu variabel 2D pada panel **Variabel Heatmap 2D** di sidebar.")
            elif len(filtered_time) < 2:
                st.warning("Rentang waktu terlalu sempit (minimal 2 timestep).")
            else:
                valid_indices = np.flatnonzero(time_mask)
                start_idx, end_idx = int(valid_indices[0]), int(valid_indices[-1])
                for v in selected_2d:
                    grid, depth_axis = get_interpolated_2d_grid(
                        active_path, file_sig, v, depths_2d, start_idx, end_idx, n_depth_bins=120
                    )
                    units = var_attrs[v]["units"]
                    long_name = var_attrs[v]["long_name"]

                    fig = go.Figure(
                        data=go.Heatmap(
                            z=grid,
                            x=filtered_time,
                            y=depth_axis,
                            colorscale=colorscale,
                            colorbar=dict(title=units),
                            hovertemplate=(
                                "Tanggal: %{x|%Y-%m-%d %H:%M}<br>"
                                "Kedalaman: %{y:.2f} m<br>"
                                f"{v}: %{{z:.3f}} {units}<extra></extra>"
                            ),
                        )
                    )
                    fig.update_layout(
                        title=f"{v} — {long_name} ({units})",
                        xaxis_title="Waktu",
                        yaxis_title="Kedalaman dari Permukaan (m)",
                        yaxis=dict(autorange="reversed"),
                        height=460,
                        margin=dict(l=60, r=30, t=50, b=50),
                    )
                    st.plotly_chart(fig, width="stretch")

        if active_tab == nav_options[1]:
            render_heatmap_tab()

        # TAB 3: 1D Time-Series & Zone Variables (isolated in fragment)
        @st.fragment
        def render_timeseries_tab() -> None:
            if not selected_1d and not selected_zone:
                st.info(
                    "Pilih variabel 1D atau Zona Sedimen pada panel **Pilihan Variabel** di sidebar untuk menampilkan grafik."
                )

            for v in selected_1d:
                raw = load_variable_array(active_path, file_sig, v)
                series = raw[time_mask, 0, 0] if raw.ndim == 3 else raw[time_mask]
                note_suffix = ""

                # Fallback to z-derived surface height or top-layer temp when GLM only writes sparse summary values (e.g. FCR)
                valid_ratio = float(np.sum(np.isfinite(series))) / max(len(series), 1)
                if v == "lake_level" and valid_ratio < 0.1 and dataset.get("surface_heights") is not None:
                    series = dataset["surface_heights"][time_mask]
                    note_suffix = " [diturunkan dari tinggi permukaan z]"
                elif v == "surface_temp" and valid_ratio < 0.1 and "temp" in classes["2d"]:
                    temp_arr = load_variable_array(active_path, file_sig, "temp")
                    t_sub = temp_arr[time_mask, :, 0, 0] if temp_arr.ndim == 4 else temp_arr[time_mask, :]
                    top_vals = np.full(t_sub.shape[0], np.nan, dtype=float)
                    for idx_t in range(t_sub.shape[0]):
                        fin_t = t_sub[idx_t][np.isfinite(t_sub[idx_t])]
                        if len(fin_t) > 0:
                            top_vals[idx_t] = fin_t[-1]
                    series = top_vals
                    note_suffix = " [diturunkan dari lapisan teratas temp]"

                df_1d = pd.DataFrame({"Waktu": filtered_time, v: series}).dropna(subset=[v])
                if df_1d.empty:
                    st.caption(f"Variabel `{v}` tidak memiliki data valid pada rentang waktu ini.")
                    continue
                units = var_attrs[v]["units"]
                long_name = var_attrs[v]["long_name"]

                fig = px.line(
                    df_1d,
                    x="Waktu",
                    y=v,
                    markers=(len(df_1d) <= 10),
                    title=f"{v} — {long_name} ({units}){note_suffix}",
                    labels={"Waktu": "Waktu", v: f"{v} ({units})"},
                )
                fig.update_layout(height=360, margin=dict(l=60, r=30, t=50, b=40))
                st.plotly_chart(fig, width="stretch")

            if selected_zone:
                st.markdown("#### Perbandingan Variabel Zona Sedimen (`nzones`)")
                for v in selected_zone:
                    raw = load_variable_array(active_path, file_sig, v)
                    z_mat = raw[time_mask, :, 0, 0] if raw.ndim == 4 else raw[time_mask, :]
                    n_zones = z_mat.shape[1]
                    df_zone = pd.DataFrame({"Waktu": filtered_time})
                    for zi in range(n_zones):
                        df_zone[f"Zona {zi + 1}"] = z_mat[:, zi]
                    df_melt = df_zone.melt(id_vars="Waktu", var_name="Zona", value_name=v).dropna(
                        subset=[v]
                    )
                    if df_melt.empty:
                        st.caption(f"Variabel zona `{v}` tidak memiliki data valid pada rentang waktu ini.")
                        continue

                    units = var_attrs[v]["units"]
                    long_name = var_attrs[v]["long_name"]
                    fig = px.line(
                        df_melt,
                        x="Waktu",
                        y=v,
                        color="Zona",
                        markers=(len(df_melt) <= 30),
                        title=f"{v} — {long_name} ({units})",
                        labels={"Waktu": "Waktu", v: f"{v} ({units})"},
                    )
                    fig.update_layout(height=380, margin=dict(l=60, r=30, t=50, b=40))
                    st.plotly_chart(fig, width="stretch")

        if active_tab == nav_options[2]:
            render_timeseries_tab()


if __name__ == "__main__":
    main()
