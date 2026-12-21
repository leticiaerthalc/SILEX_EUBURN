#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 09:16:52 2026

@author: erthalcordeirol

1 - Convert UHSAS and GRIMM to STP conditions

2 - Combine SMPS full scans with the UHSAS and GRIMM measurements related to the same time period

3 - The first intruments bins were removed because of their LOD

"""

# %% SOURCES

# GRIMM: Clary, O. & Denjean, C. (2026).  EUBURN_SILEX_SAFIRE-ATR42_CNRM_Grimm-Aerosol-size-distribution.  [dataset].  Aeris.  https://doi.org/10.25326/877
# TDYN: Denjean, C. (2025).  SILEX-2025_SAFIRE-ATR42_SAFIRE_CORE_TDYN Thermodynamic and dynamic data 1HZ.  [dataset].  Aeris.  https://doi.org/10.25326/818
# UHSAS: Denjean, C. (2025).  SILEX-2025_SAFIRE-ATR42_SAFIRE_UHSAS Aerosol UHSAS.  [dataset].  Aeris.  https://doi.org/10.25326/821
# SMPS: Clary, O. & Denjean, C. (2026).  EUBURN_SILEX_SAFIRE-ATR42_CNRM_SMPS-Aerosol-size-distribution.  [dataset].  Aeris.  https://doi.org/10.25326/865
# pkl_file_path and csv_file_path: Erthal Cordeiro, L., VELAZQUEZ GARCIA, A., & Denjean, C. (2026). SILEX atmospheric layer classification: flight-by-flight manual and K-Means (v2) (Version v2.0.1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24533655
        # Both refer to the sheet 2 in the DOI above, however the PKL is a dataset per second (available upon request)
# %% ----------------------- Libraries and Parameters

import os
import pickle

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

import warnings


density_aerosol = 1.2          # g cm-3

# STP reference conditions
ref_temp_K = 273.15            # 0 °C
ref_pressure_hPa = 1013.25     # hPa

# Variables used as the measurement conditions of the GRIMM sample.
P_VAR = 'P_CABIN'
T_VAR = 'T_CABIN'

base_dir = "/home/erthalcordeirol/Documents/SILEX/"

# %% ----------------------- dictionaries and lists
all_flights = ['as250019', 'as250020', 'as250021', 'as250022', 'as250023','as250026', 'as250027', 'as250028', 'as250029', 'as250030', 'as250031']
all_dates = ['20250715', '20250717', '20250718', '20250719', '20250722', '20250726', '20250727', '20250729', '20250731', '20250802', '20250803']

bins_SMPS = [
    10.71, 11.10, 11.55, 12.00, 12.40, 12.85, 13.35, 13.85, 14.35, 14.85,
    15.40, 16.00, 16.55, 17.15, 17.80, 18.45, 19.15, 19.85, 20.55, 21.30,
    22.10, 22.90, 23.70, 24.55, 25.45, 26.40, 27.40, 28.40, 29.44, 30.55,
    31.65, 32.79, 33.99, 35.24, 36.54, 37.84, 39.24, 40.69, 42.14, 43.69,
    45.29, 46.94, 48.69, 50.49, 52.34, 54.24, 56.24, 58.34, 60.44, 62.64,
    64.94, 67.29, 69.74, 72.34, 75.04, 77.74, 80.54, 83.54, 86.64, 89.79,
    93.04, 96.43, 99.98, 103.63, 107.43, 111.38, 115.48, 119.73, 124.08, 128.63,
    133.38, 138.23, 143.28, 148.53, 153.97, 159.62, 165.47, 171.57, 177.87, 184.37,
    191.12, 198.12, 205.37, 212.87, 220.66, 228.76, 237.11, 245.81, 254.86, 264.21,
    273.86, 283.85, 294.25, 305.05, 316.25, 327.85, 339.85, 352.29, 365.19, 378.54,
    392.39, 406.78, 421.73, 437.18, 453.18, 469.77, 486.98
]

Bins_UHSAS = [
    40.0, 49.7, 59.39, 69.09, 78.79, 88.48, 98.18, 107.88, 117.58, 127.27,
    136.97, 146.67, 156.36, 166.06, 175.76, 185.45, 195.15, 204.85, 214.55, 224.24,
    233.94, 243.64, 253.33, 263.03, 272.73, 282.42, 292.12, 301.82, 311.52, 321.21,
    330.91, 340.61, 350.3, 360.0, 369.7, 379.39, 389.09, 398.79, 408.48, 418.18,
    427.88, 437.58, 447.27, 456.97, 466.67, 476.36, 486.06, 495.76, 505.45, 515.15,
    524.85, 534.55, 544.24, 553.94, 563.64, 573.33, 583.03, 592.73, 602.42, 612.12,
    621.82, 631.52, 641.21, 650.91, 660.61, 670.3, 680.0, 689.7, 699.39, 709.09,
    718.79, 728.48, 738.18, 747.88, 757.58, 767.27, 776.97, 786.67, 796.36, 806.06,
    815.76, 825.45, 835.15, 844.85, 854.55, 864.24, 873.94, 883.64, 893.33, 903.03,
    912.73, 922.42, 932.12, 941.82, 951.52, 961.21, 970.91, 980.61, 990.3, 1000.0
]

Bins_UHSAS = np.array(Bins_UHSAS)
lower_bnds_u = Bins_UHSAS[:-1]
upper_bnds_u = Bins_UHSAS[1:]
dlogDp_u = np.log10(upper_bnds_u) - np.log10(lower_bnds_u)
mean_D_UHSAS = (lower_bnds_u + upper_bnds_u) / 2.0

# Storage dictionaries for in-memory datasets
ds_uhsas_dict = {}
ds_smps_dict = {}
ds_GRIMM_dict = {}

pkl_file_path = (
    "/home/erthalcordeirol/Documents/SILEX/03_Data/Clustered_data/SILEX_Clustered_Local_Other_1Hz_v4.pkl"
)
print(f"Loading cluster database: {pkl_file_path} ...")
with open(pkl_file_path, "rb") as f_pkl:
    df_clusters_raw = pickle.load(f_pkl)
    
# %% ------------------------- functions

def decode_cf_time_array(file_path):
    with xr.open_dataset(file_path, decode_cf=False) as ds_raw:
        t_var = next(
            (d for d in ["time", "TIME", "Time"] if d in ds_raw.variables), None
        )
        raw_vals = ds_raw[t_var].values
        units_str = ds_raw[t_var].attrs.get("units", "")
        if "since" in units_str:
            ref_str = units_str.split("since")[-1].replace("Z", "").strip()
            ref_dt = pd.to_datetime(ref_str)
            dt_series = ref_dt + pd.to_timedelta(raw_vals, unit="s")
            return dt_series.to_numpy(dtype="datetime64[ns]")
        else:
            return pd.to_datetime(raw_vals).to_numpy(dtype="datetime64[ns]")

smps_dir = os.path.join(
    base_dir, "03_Data/SMPS/EUBURN_SILEX_SAFIRE-ATR42_CNRM_SMPS-Aerosol-size-distribution")
FLIGHT_DATES = dict(zip(all_flights, all_dates))

_cache = {}

def load_flight(flight):
    if flight in _cache:
        return _cache[flight]
    date = FLIGHT_DATES[flight]
    key = (flight, date)
    if key not in ds_uhsas_dict:
        raise FileNotFoundError(f"no UHSAS data in memory for {key}")

    # SMPS: only thing still read from disk
    f_s = os.path.join(smps_dir, f"EUBURN_SILEX_SAFIRE-ATR42_CNRM_SMPS-Aerosol-size-distribution_L2_{date}_{flight}_V2.nc")
    with xr.open_dataset(f_s, decode_cf=False) as ds:
        t_s0, t_s1 = get_smps_cycle_bounds(ds, date, active_scan_only=True)
        vn = "number_size_distribution" if "number_size_distribution" in ds else "dNdlogDp"
        dn = "diameter" if "diameter" in ds else "Dp"
        dp_raw, N_raw = ds[dn].values, ds[vn].values
        m = dp_raw >= 40 #slice smps
        dp_s, N_s = dp_raw[m], N_raw[:, m]

    # UHSAS from memory, >= 80 nm
    u = ds_uhsas_dict[key].sel(Dp=slice(150, None))
    # GRIMM from memory, from the 3rd bin (optional)
    g = ds_GRIMM_dict[key].isel(Dp=slice(2, None)) if key in ds_GRIMM_dict else None

    _cache[flight] = dict(
        t_s0=t_s0, t_s1=t_s1, dp_s=dp_s, N_s=N_s,
        t_u=u['time'].values, dp_u=u['Dp'].values,
        N_u=u['dNdlogDp'].values, dlog_u=u['dlogDp'].values,
        t_g=g['time'].values if g is not None else None,
        dp_g=g['Dp'].values if g is not None else None,
        N_g=g['dNdlogDp'].values if g is not None else None,
    )
    return _cache[flight]

def get_smps_cycle_bounds(ds_raw, date_str, active_scan_only=True, scan_ramp_s=120.0):
    t_var = next((d for d in ["time", "TIME", "Time"] if d in ds_raw.variables), None)
    units_str = ds_raw[t_var].attrs.get(
        "units",
        f"seconds since {date_str[:4]}-{date_str[4:6]}-{date_str[6:]} 00:00:00Z",
    )
    ref_str = units_str.split("since")[-1].replace("Z", "").strip()
    ref_dt = pd.to_datetime(ref_str)

    # Récupérer les temps depuis le fichier NetCDF
    t_raw = ds_raw[t_var].values
    t_smps = ref_dt + pd.to_timedelta(t_raw, unit="s")
    t_smps = t_smps.to_numpy(dtype="datetime64[ns]")

    if "time_bnds" in ds_raw.variables:
        bnds = ds_raw["time_bnds"].values
        start_dt = ref_dt + pd.to_timedelta(bnds[:, 0], unit="s")
        if active_scan_only:
            end_dt = start_dt + pd.to_timedelta(scan_ramp_s, unit="s")
        else:
            end_dt = ref_dt + pd.to_timedelta(bnds[:, 1], unit="s")
    else:
        nominal_cycle = 150.0
        midpoints = ref_dt + pd.to_timedelta(t_raw, unit="s")
        start_dt = midpoints - pd.to_timedelta(nominal_cycle / 2.0, unit="s")
        if active_scan_only:
            end_dt = start_dt + pd.to_timedelta(scan_ramp_s, unit="s")
        else:
            end_dt = start_dt + pd.to_timedelta(nominal_cycle, unit="s")

    # Convertir en datetime64[ns] et s'assurer que les tailles correspondent
    start_dt = start_dt.to_numpy(dtype="datetime64[ns]")
    end_dt = end_dt.to_numpy(dtype="datetime64[ns]")

    # Vérifier que les tailles correspondent à t_smps
    assert len(start_dt) == len(t_smps), f"Taille de start_dt ({len(start_dt)}) != taille de t_smps ({len(t_smps)})"
    assert len(end_dt) == len(t_smps), f"Taille de end_dt ({len(end_dt)}) != taille de t_smps ({len(t_smps)})"

    return start_dt, end_dt

def scan_curves(flight, scans):
    """Uma curva UHSAS + SMPS (+ Grimm) por scan SMPS válido, em grades comuns."""
    F = load_flight(flight)
    rows = []
    for i in scans:
        if not (0 <= i < len(F["t_s0"])):
            continue
        s = F["N_s"][i]
        m = (F["t_u"] >= F["t_s0"][i]) & (F["t_u"] <= F["t_s1"][i])
        if m.sum() == 0 or np.all(np.isnan(s)):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            u = np.nanmean(F["N_u"][m], 0)
        if np.all(np.isnan(u)):
            continue
        norm = np.nanmax(u) if NORMALISE else 1.0
        u_g = np.interp(np.log10(G_U), np.log10(F["dp_u"]), u / norm, left=np.nan, right=np.nan)
        s_g = np.interp(np.log10(G_S), np.log10(F["dp_s"]), s / norm, left=np.nan, right=np.nan)

        # Grimm: mesma janela do scan SMPS, normalizado pelo mesmo pico do UHSAS
        g_g = None
        if F["t_g"] is not None and G_G is not None:
            mg = (F["t_g"] >= F["t_s0"][i]) & (F["t_g"] <= F["t_s1"][i])
            if mg.any():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    g = np.nanmean(F["N_g"][mg], 0)
                if not np.all(np.isnan(g)):
                    g_g = np.interp(np.log10(G_G), np.log10(F["dp_g"]), g / norm,
                                    left=np.nan, right=np.nan)

        rows.append(dict(flight=flight, scan=i, u=u_g, s=s_g, g=g_g,
                         gmd=gmd_uhsas(F["dp_u"], F["dlog_u"], u)))
    return rows

def campaign_stats(kind):
    rows = []
    for fl, scans in CAMPAIGN[kind].items():
        try:
            rows += scan_curves(fl, scans)
        except FileNotFoundError as e:
            print(f"  [skip] {fl}: missing file {e}")
    U = np.array([r["u"] for r in rows])
    S = np.array([r["s"] for r in rows])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = dict(
            kind=kind, n=len(rows), flights=sorted({r["flight"] for r in rows}),
            u_med=np.nanmedian(U, 0), u_q1=np.nanpercentile(U, 25, 0), u_q3=np.nanpercentile(U, 75, 0),
            s_med=np.nanmedian(S, 0),
            s_q1=np.nanpercentile(S, 25, 0), s_q3=np.nanpercentile(S, 75, 0),   # <- SMPS IQR
            per_flight={fl: np.nanmean(np.array([r["u"] for r in rows if r["flight"] == fl]), 0)
                        for fl in sorted({r["flight"] for r in rows})},
            gmd=np.array([r["gmd"] for r in rows]), rows=rows,
        )
    return out

def gmd_uhsas(dp_u, dlog_u, u):
    """Number-weighted geometric mean diameter from the UHSAS (>= D_MIN_MEAN)."""
    k = (dp_u >= D_MIN_MEAN) & ~np.isnan(u)
    w = u[k] * dlog_u[k]
    return 10 ** (np.sum(w * np.log10(dp_u[k])) / np.sum(w))

def case_stats(flight, scans):
    """Mean +/- std over scans/sweeps for one case study (panels a, b)."""
    F = load_flight(flight)
    scans = [i for i in scans if 0 <= i < len(F["t_s0"]) and not np.all(np.isnan(F["N_s"][i]))]

    # UHSAS sweeps inside the selected SMPS scan windows
    m_u = np.zeros(F["t_u"].size, dtype=bool)
    for i in scans:
        m_u |= (F["t_u"] >= F["t_s0"][i]) & (F["t_u"] <= F["t_s1"][i])

    # Grimm sweeps inside the same windows (if a Grimm file exists)
    has_g = F["t_g"] is not None
    m_g = None
    if has_g:
        m_g = np.zeros(F["t_g"].size, dtype=bool)
        for i in scans:
            m_g |= (F["t_g"] >= F["t_s0"][i]) & (F["t_g"] <= F["t_s1"][i])
        has_g = bool(m_g.any())
        
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s_mean = np.nanmean(F["N_s"][scans], 0)
        s_std = np.nanstd(F["N_s"][scans], 0)
        n_s = np.sum(np.isfinite(F["N_s"][scans]), 0)
        s_sem = np.where(n_s > 0, s_std / np.sqrt(np.maximum(n_s, 1)), np.nan)
        
        u_mean = np.nanmean(F["N_u"][m_u], 0)
        u_std = np.nanstd(F["N_u"][m_u], 0)
        n_u = np.sum(np.isfinite(F["N_u"][m_u]), 0)
        u_sem = np.where(n_u > 0, u_std / np.sqrt(np.maximum(n_u, 1)), np.nan)
        
        g_mean = np.nanmean(F["N_g"][m_g], 0) if has_g else None
        g_std = np.nanstd(F["N_g"][m_g], 0) if has_g else None
        if has_g:
            n_g = np.sum(np.isfinite(F["N_g"][m_g]), 0)
            g_sem = np.where(n_g > 0, g_std / np.sqrt(np.maximum(n_g, 1)), np.nan)
        else:
            g_sem = None

    return dict(flight=flight, scans=scans, dp_s=F["dp_s"], N_s=F["N_s"][scans],
                s_mean=s_mean, s_std=s_std, s_sem=s_sem,
                dp_u=F["dp_u"], u_mean=u_mean, u_std=u_std, u_sem=u_sem, n_uhsas=int(m_u.sum()),
                d_mean=gmd_uhsas(F["dp_u"], F["dlog_u"], u_mean),
                dp_g=F["dp_g"] if has_g else None,
                g_mean=g_mean, g_std=g_std, g_sem=g_sem,
                n_grimm=int(m_g.sum()) if has_g else 0)

# %% import data and normalize UHSAS and GRIMM to STP

for flight, date in zip(all_flights, all_dates):
    f_tdyn = os.path.join(
        base_dir,
        f'03_Data/SILEX-2025_SAFIRE-ATR42_SAFIRE_CORE_TDYN_1HZ_L2/'
        f'SILEX-2025_SAFIRE-ATR42_SAFIRE_CORE_TDYN_1HZ_{date}_{flight}_L2_V1.nc') # DOI: 
    f_GRIMM = os.path.join(
        base_dir,
        f'03_Data/EUBURN_SILEX_SAFIRE-ATR42_CNRM_Grimm-Aerosol-size-distribution/'
        f'EUBURN_SILEX_SAFIRE-ATR42_CNRM_Grimm-Aerosol-size-distribution_L2_{date}_{flight}_V1.nc')

    f_smps = os.path.join(
            base_dir,
            "03_Data/SMPS/EUBURN_SILEX_SAFIRE-ATR42_CNRM_SMPS-Aerosol-size-distribution", # DOI: 
        )

    csv_file_path = os.path.join(
        base_dir, "Results/Measurement properties", "Optical_Properties_Summary.csv"
    )
    if not (os.path.exists(f_tdyn) and os.path.exists(f_GRIMM)):
        print(f"Skipping flight {flight}: input GRIMM file(s) not found.")
        continue
    
    f_uhsas = os.path.join(base_dir, f'03_Data/UHSAS/SILEX-2025_SAFIRE-ATR42_SAFIRE_UHSAS_1HZ_L1/SILEX-2025_SAFIRE-ATR42_SAFIRE_UHSAS_1HZ_{date}_{flight}_L1_V1.nc')
    
    if not (os.path.exists(f_tdyn) and os.path.exists(f_uhsas)):
        print(f"Skipping flight {flight}: Input UHSAS file(s) not found.")
        continue

    print(f"Processing flight: {flight} ({date})...")

    with xr.open_dataset(f_tdyn) as ds_tdyn, xr.open_dataset(f_GRIMM) as ds_GRIMM: #grimm conversion

        # 1. Bins taken from the file (15 bins)
        Dp_nm = ds_GRIMM['diameter'].values                 # geometric mean [nm]
        edges = ds_GRIMM['diameter_bnds'].values            # (15, 2) [nm]
        lower_bnds = edges[:, 0]
        upper_bnds = edges[:, 1]
        dlogDp_g = np.log10(upper_bnds) - np.log10(lower_bnds)

        # 2. Align aircraft data to GRIMM time (1 Hz, nearest, max 2 s gap)
        ds_tdyn_aligned = ds_tdyn.reindex(
            time=ds_GRIMM.time, method="nearest", tolerance=np.timedelta64(2, 's'))

        p_hPa = ds_tdyn_aligned[P_VAR].values.astype(float)
        t_K = ds_tdyn_aligned[T_VAR].values.astype(float)

        # Unit guards (check the attrs of your TDYN file to be sure)
        if np.nanmedian(p_hPa) > 2000:      
            p_hPa = p_hPa / 100.0
        if np.nanmedian(t_K) < 150:         
            t_K = t_K + ref_temp_K

        p_hPa[p_hPa <= 0] = np.nan
        t_K[t_K <= 0] = np.nan

        # 3. STP conversion factor: C_stp = C_meas * (P0/P) * (T/T0)
        stp_factor = (ref_pressure_hPa / p_hPa) * (t_K / ref_temp_K)

        # 4. dN/dlogDp as measured (L2) -> DataFrame (time x diameter)
        df_dNdlogDp_meas = pd.DataFrame(
            ds_GRIMM['number_size_distribution'].values,
            index=ds_GRIMM['time'].values,
            columns=Dp_nm)

        # 5. Convert to STP
        df_dNdlogDp = df_dNdlogDp_meas.mul(stp_factor, axis=0)    # dN/dlogDp [cm-3 STP]
        df_dN = df_dNdlogDp.mul(dlogDp_g, axis=1)                   # dN per bin [cm-3 STP]

        # 6. Volume and mass
        v_particle_um3 = (np.pi / 6.0) * (Dp_nm * 1e-3) ** 3      # um3 per particle
        df_dV = df_dN.mul(v_particle_um3, axis=1)                 # um3 cm-3 (STP)

        # 1 um3 cm-3 * 1 g cm-3 = 1 ug m-3
        total_mass = df_dV.sum(axis=1, min_count=1).values * density_aerosol   # ug m-3 (STP)

        # 7. Total number concentration (STP), integrated vs. from file
        total_N_integrated = df_dN.sum(axis=1, min_count=1).values
        total_N_file_stp = ds_GRIMM['total_number_concentration'].values * stp_factor
        
        # 8. Build output dataset
        ds_corrected_g = xr.Dataset(
            data_vars={
                'dN': (['time', 'Dp'], df_dN.values, {
                    'long_name': 'Particle number concentration per bin at STP',
                    'units': 'cm-3'}),
                'dNdlogDp': (['time', 'Dp'], df_dNdlogDp.values, {
                    'long_name': 'Particle number size distribution dN/dlogDp at STP',
                    'units': 'cm-3'}),
                'dNdlogDp_measured': (['time', 'Dp'], df_dNdlogDp_meas.values, {
                    'long_name': 'Original L2 dN/dlogDp (not STP-corrected)',
                    'units': 'cm-3'}),
                'dV': (['time', 'Dp'], df_dV.values, {
                    'long_name': 'Aerosol volume concentration per bin at STP',
                    'units': 'um3 cm-3'}),
                'total_mass': (['time'], total_mass, {
                    'long_name': f'Aerosol total mass concentration at STP (density={density_aerosol} g/cm3)',
                    'units': 'ug m-3'}),
                'total_number_integrated': (['time'], total_N_integrated, {
                    'long_name': 'Total number concentration integrated over the 15 bins at STP',
                    'units': 'cm-3'}),
                'total_number_file_stp': (['time'], total_N_file_stp, {
                    'long_name': 'total_number_concentration from L2 file converted to STP',
                    'units': 'cm-3'}),
                'STP_factor': (['time'], stp_factor, {
                    'long_name': 'Multiplicative factor measured -> STP',
                    'units': '1'}),
                'pressure': (['time'], p_hPa, {
                    'long_name': f'{P_VAR} used for STP conversion', 'units': 'hPa'}),
                'temperature': (['time'], t_K, {
                    'long_name': f'{T_VAR} used for STP conversion', 'units': 'K'}),
            },
            coords={
                'time': ds_GRIMM['time'].values,
                'Dp': Dp_nm,
                'Dp_lower': ('Dp', lower_bnds),
                'Dp_upper': ('Dp', upper_bnds),
                'dlogDp': ('Dp', dlogDp_g),
            },
            attrs={
                'title': f'Corrected GRIMM dataset (STP) for SILEX-2025 flight {flight}',
                'flight_number': flight,
                'date': date,
                'reference_temperature_K': ref_temp_K,
                'reference_pressure_hPa': ref_pressure_hPa,
                'particle_density_g_cm3': density_aerosol,
                'conditions_source': f'{P_VAR}, {T_VAR}',
            })

        ds_corrected_g['Dp'].attrs = {'long_name': 'Bin geometric mean diameter', 'units': 'nm'}
        ds_corrected_g['Dp_lower'].attrs = {'long_name': 'Bin lower boundary', 'units': 'nm'}
        ds_corrected_g['Dp_upper'].attrs = {'long_name': 'Bin upper boundary', 'units': 'nm'}

        # Load into memory so the data survive after the files are closed
        ds_GRIMM_dict[(flight, date)] = ds_corrected_g.load()
        
    with xr.open_dataset(f_tdyn) as ds_tdyn, xr.open_dataset(f_uhsas) as ds_uhsas: # UHSAS conversion
         # 1. Align time series
         ds_tdyn_aligned = ds_tdyn.reindex(time=ds_uhsas.time, method="nearest")
         
         # 2. Extract & Guard Flow Rates
         p_amb = ds_tdyn_aligned['P_CABIN'].values
         t_amb_k = ds_tdyn_aligned['T_CABIN'].values + ref_temp_K
         flow_meas = ds_uhsas['UHSAS_FLOW'].values / 60
     
         flow_stp = flow_meas * (ref_temp_K / t_amb_k) * (p_amb / ref_pressure_hPa)
         flow_stp[flow_stp <= 0] = np.nan # Prevent division by zero
     
         # 3. Create DataFrame (Time x Mean Diameter Bins)
         df_counts = pd.DataFrame(
             ds_uhsas['UHSAS_COUNT'].values, 
             index=ds_uhsas['time'].values, 
             columns=mean_D_UHSAS
         )
         
         # 4. Matrix Operations
         df_dN = df_counts.div(flow_stp, axis=0)        # dN [cm-3]
         df_dNdlogDp = df_dN.div(dlogDp_u, axis=1)        # dN/dlogDp [cm-3]
         Dp_um = mean_D_UHSAS * 1e-3                     # Dp [nm] * 1e-3 -> [um]
         v_particle_um3 = (np.pi / 6.0) * (Dp_um ** 3)  # Single particle volume per bin: (pi/6) * Dp^3 [um3]
         df_dV = df_dN.multiply(v_particle_um3, axis=1) # Volume concentration per bin [um3 cm-3]
         
         # Total mass concentration per second [ug m-3]
         total_mass = df_dV.sum(axis=1).values * density_aerosol
         
         ds_corrected_u = xr.Dataset(
             data_vars={
                 'dN': (['time', 'Dp'], df_dN.values, {
                     'long_name': 'Corrected Particle Concentration',
                     'units': 'cm-3'
                 }),
                 'dNdlogDp': (['time', 'Dp'], df_dNdlogDp.values, {
                     'long_name': 'Normalized Particle Size Distribution dN/dlogDp',
                     'units': 'cm-3'
                 }),
                 'dV': (['time', 'Dp'], df_dV.values, {
                     'long_name': 'Aerosol Volume Concentration per bin',
                     'units': 'um3 cm-3'
                 }),
                 'total_mass': (['time'], total_mass, {
                     'long_name': f'Corrected Aerosol Total Mass Concentration (density={density_aerosol} g/cm3)',
                     'units': 'ug m-3'
                 }),
                 'UHSAS_FLOW_STP': (['time'], flow_stp, {
                     'long_name': 'Sample Flow Rate at STP',
                     'units': 'cm3 s-1'
                 })
             },
             coords={
                 'time': ds_uhsas['time'].values,
                 'Dp': mean_D_UHSAS,
                 'Dp_lower': ('Dp', lower_bnds_u),
                 'Dp_upper': ('Dp', upper_bnds_u),
                 'dlogDp': ('Dp', dlogDp_u)
             },
             attrs={
                 'title': f'Corrected UHSAS Dataset for SILEX-2025 flight {flight}',
                 'flight_number': flight,
                 'date': date,
                 'reference_temperature_K': ref_temp_K,
                 'reference_pressure_hPa': ref_pressure_hPa,
                 'particle_density_g_cm3': density_aerosol
             }
         )

         ds_corrected_u['Dp'].attrs = {'long_name': 'Bin Mean Diameter', 'units': 'nm'}
         ds_corrected_u['Dp_lower'].attrs = {'long_name': 'Bin Lower Boundary', 'units': 'nm'}
         ds_corrected_u['Dp_upper'].attrs = {'long_name': 'Bin Upper Boundary', 'units': 'nm'}

         ds_uhsas_dict[(flight, date)] = ds_corrected_u
         
# %% ---------------- plot smps x uhsas x grimm

cluster_flight_nums = ["19", "20", "21", "22", "23", "26", "27"]

# --- 2. Load Plume Event Table (Optical Properties CSV) ---
df_summary = pd.DataFrame()
if os.path.exists(csv_file_path):
    df_summary = pd.read_csv(csv_file_path, sep=None, engine="python")
    df_summary["Start_Time"] = pd.to_datetime(df_summary["Start_Time"])
    df_summary["End_Time"] = pd.to_datetime(df_summary["End_Time"])

    if "Duration_s" not in df_summary.columns:
        df_summary["Duration_s"] = (
            df_summary["End_Time"] - df_summary["Start_Time"]
        ).dt.total_seconds()
    else:
        df_summary["Duration_s"] = pd.to_numeric(df_summary["Duration_s"])

    df_summary = df_summary[df_summary["Duration_s"] >= 150].copy()

    is_f26 = df_summary["Flight_ID"].str.lower() == "as250026"
    drop_mask = is_f26 & (
        (df_summary.get("Raw_Status", "") == "Cluster_4")
        | (
            df_summary.get("Segmentation_Source", pd.Series(dtype=object))
            == "Cluster_4"
        )
    )
    df_summary = df_summary[~drop_mask].copy()

    for col in ["Raw_Status", "Segmentation_Source", "Manual Classification"]:
        if col in df_summary.columns:
            df_summary.loc[
                (df_summary["Flight_ID"].str.lower() == "as250026")
                & (df_summary[col].isin(["Cluster_3", "Cluster_5"])),
                col,
            ] = "Cluster_3+5"

# --- 3. Load Clustered Time Series (PKL File) ---


df_clusters = pd.DataFrame({
    "flight_id": df_clusters_raw["flight id"].astype(str).str.lower().str.strip(),
    "time": pd.to_datetime(df_clusters_raw["time"]),
    "cluster": pd.to_numeric(df_clusters_raw["cluster"], errors="coerce"),
})

# SMPS scan indices per flight, per plume type
CAMPAIGN = { 
    "Local_1": # Didn't use F23 and F28 because there weren't measurements done there
        {"as250026":  [22,23,24,25,26,27]}, # [26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55],,22, 23, 24, 26, 27 #, 50,51,52,53,54,55,56,57],#,[22, 23, 24, 26, 27, 36, 37, 38, 38, 39,40],
    "Local_2": # Didn't use F23 and F28 because there weren't measurements done there
       { "as250026": [40,41,42]},
        "Local_3":  # Didn't use F23 and F28 because there weren't measurements done there
            {"as250026": [48,49,50,51,52,53,54,55]},
    # "LRT": {
    #     "as250019":  [23, 24, 57, 59, 60, 61, 62, 63, 64, 65, 66, 67]}, 
    #     "as250021": [4,5,6,7],
    #     "as250027": [16,17,19,20,21,22,23,24,25,30,31,32],#15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32
    #     "as250030": [18,19,20,21],
    #     "as250031": [26,48,49]

    }
    

# case studies for panels (a) and (b)
CASE_LOCAL_1 = ("as250026", CAMPAIGN["Local_1"]["as250026"])
CASE_LOCAL_2 = ("as250026", CAMPAIGN["Local_2"]["as250026"])
CASE_LOCAL_3 = ("as250026", CAMPAIGN["Local_3"]["as250026"])

# CASE_LRT   = ("as250027", CAMPAIGN["LRT"]["as250027"])

D_MIN_MEAN = 80    # nm, lower limit for the mean diameter (UHSAS only)
NORMALISE  = False    # panel (c): each scan divided by its own UHSAS peak
LOGY       = False   # panel (c): log y-axis (use with NORMALISE=False for absolute values)
SHOW_SMPS  = True    # panel (c): SMPS median + IQR band below 80 nm

C_UHSAS, C_SMPS, C_GRIMM, C_TXT = "#1a1ab5", "#2ca02c", "#e6ab02", "#e01010"
COL = {"Local": "#d95f02", "LRT": "#6a3d9a"}
xticks = [50, 100, 200, 300, 500, 800]

G_U = np.logspace(np.log10(80), np.log10(1000), 70)    # common UHSAS grid
G_S = np.logspace(np.log10(40), np.log10(1000), 90)    # common SMPS grid
if ds_GRIMM_dict:
    dp_all = np.concatenate([d['Dp'].values[2:] for d in ds_GRIMM_dict.values()])
    G_G = np.logspace(np.log10(dp_all.min()), np.log10(dp_all.max()), 40)
else:
    G_G = None          

for fl, sc in [CASE_LOCAL_1, CASE_LOCAL_2, CASE_LOCAL_3]:
    F = load_flight(fl)
    print(fl, "t_g is None:", F["t_g"] is None)
    if F["t_g"] is not None:
        for i in sc:
            mg = (F["t_g"] >= F["t_s0"][i]) & (F["t_g"] <= F["t_s1"][i])
            print(f"  scan {i}: n_grimm={mg.sum()}, g_max={np.nanmax(F['N_g'][mg]) if mg.any() else None}")
# XMAX_C = 2500                # nm; limite superior do painel (c), ex.: 3000 para ver mais bins do Grimm

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.linewidth": 1.1, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": True,
    "xtick.major.size": 5, "ytick.major.size": 5,
})


# ---------------- compute ----------------
cases = [
    dict(tag="(a)", d=case_stats(*CASE_LOCAL_1)),
    dict(tag="(b)", d=case_stats(*CASE_LOCAL_2)),
    dict(tag="(c)", d=case_stats(*CASE_LOCAL_3)),

]
camp = {k: campaign_stats(k) for k in CAMPAIGN}

print("\n=== Case studies ===")
# for c_ in cases:
#     print(f"{c_['label']}: {len(c_['d']['scans'])} scans, {c_['d']['n_uhsas']} UHSAS sweeps, "
#           f"{c_['d']['n_grimm']} Grimm sweeps, GMD(>={D_MIN_MEAN:.0f} nm) = {c_['d']['d_mean']:.0f} nm")

local_1 = ', '.join(map(str, CASE_LOCAL_1[1]))
local_2 = ', '.join(map(str, CASE_LOCAL_2[1]))
local_3 = ', '.join(map(str, CASE_LOCAL_3[1]))



# ---------------- plotting helpers ----------------
def style_x(ax):

    # ax.set_xlim(40, 1000)
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis="x", labelsize=9)


def draw_case(ax, case):
    d = case["d"]

    # Combined curve for mode detection
    dp_comb = np.concatenate([d["dp_s"], d["dp_u"]])
    y_comb = np.concatenate([d["s_mean"], d["u_mean"]])

    ok = np.isfinite(y_comb)
    grid = np.logspace(np.log10(dp_comb[ok].min()), np.log10(dp_comb[ok].max()), 120)
    y_i = np.interp(np.log10(grid), np.log10(dp_comb[ok]), y_comb[ok])
    w = 9
    y_sm = np.convolve(y_i, np.ones(w) / w, mode="same")
    half = w // 2
    idx = np.argmax(y_sm[half:-half]) + half
    dp_mode, y_mode = grid[idx], y_sm[idx]

    # Mean curves
    # ax.plot(d["dp_u"], d["u_mean"], color=C_UHSAS, lw=1.8,
    #         label=f"UHSAS mean (1 Hz, n={d['n_uhsas']})")
    # ax.plot(d["dp_s"], d["s_mean"], color=C_SMPS, lw=1.8,
    #         label="SMPS mean")
# Bandas de ±1 SEM (erro padrão da média)
    ax.fill_between(d["dp_s"], np.clip(d["s_mean"] - d["s_sem"], 0, None),
                    d["s_mean"] + d["s_sem"], color=C_SMPS, alpha=0.20, lw=0)
    ax.fill_between(d["dp_u"], np.clip(d["u_mean"] - d["u_sem"], 0, None),
                    d["u_mean"] + d["u_sem"], color=C_UHSAS, alpha=0.20, lw=0)

    ax.plot(d["dp_u"], d["u_mean"], color=C_UHSAS, lw=5,
            label=f"UHSAS mean ± SEM (1 Hz, n={d['n_uhsas']})")
    ax.plot(d["dp_s"], d["s_mean"], color=C_SMPS, lw=5,
            label="SMPS mean ± SEM")

    if d.get("g_mean") is not None:
        ax.fill_between(d["dp_g"], np.clip(d["g_mean"] - d["g_sem"], 0, None),
                        d["g_mean"] + d["g_sem"], color=C_GRIMM, alpha=0.20, lw=0)
        ax.plot(d["dp_g"], d["g_mean"], color=C_GRIMM, lw=5,
            label=f"Grimm mean ± SEM (1 Hz, n={d['n_grimm']})")

    # Mode marker + line
    # ax.plot(dp_mode, y_mode, marker="D", markersize=6.5, color=C_TXT,
    #         markeredgecolor="white", markeredgewidth=0.8, linestyle="None", zorder=6)
    # ax.axvline(dp_mode, color=C_TXT, ls="--", lw=1.3, label=rf"Mode = {dp_mode:.0f} nm")

    style_x(ax)
    ax.set_xscale("log")
    # ax.set_yscale("log")  # uncomment if you prefer a log y-axis
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r"dN/dlogD$_p$ (cm$^{-3}$)")
    ax.legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.5)
    ax.text(0.02, 0.95, f"{case['tag']}", transform=ax.transAxes,
            ha="left", va="top", color=C_TXT, fontweight="bold", fontsize=10)
    ax.set_xlabel("Particle diameter (nm)")


# ---------------- figure ----------------
fig = plt.figure(figsize=(15, 4))

plt.suptitle("Comparison of aerosol number size distribution",y=1.1)
plt.figtext(0,-0.2, f"SMPS Scans:\n Plume 1: {local_1}\n Plume 2: {local_2}\n Plume 3: {local_3}", ha="left", fontsize=10)

gs = GridSpec(1, 3, figure=fig, wspace=0.27, hspace=1.5)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1], sharex=ax_a)
ax_c = fig.add_subplot(gs[0, 2])

draw_case(ax_a, cases[0])
draw_case(ax_b, cases[1])
draw_case(ax_c, cases[2])

# plt.setp(ax_a.get_xticklabels(), visible=False)



fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.09)

plt.show()

         
# %% test
# key = ('as250019', '20250715')
# u = ds_uhsas_dict[key].sel(Dp=slice(80, None))     # UHSAS from 80 nm
# g = ds_GRIMM_dict[key].isel(Dp=slice(2, None))     # GRIMM from the 3rd bin

# fig, ax = plt.subplots(figsize=(7, 5))
# ax.plot(u['Dp'], u['dNdlogDp'].mean('time'), label='UHSAS')
# ax.plot(g['Dp'], g['dNdlogDp'].mean('time'), label='GRIMM')
# ax.set_xscale('log')
# ax.set_yscale('log')
# ax.set_xlabel('Dp (nm)')
# ax.set_ylabel('dN/dlogDp (cm$^{-3}$, STP)')
# ax.legend()
# plt.show()

# %% check if dndlogdp for smps is correct

# f_s = os.path.join(smps_dir, "EUBURN_SILEX_SAFIRE-ATR42_CNRM_SMPS-Aerosol-size-distribution_L2_20250718_as250021_V2.nc")
# with xr.open_dataset(f_s, decode_cf=False) as ds:
#     dp = ds['diameter'].values
#     b = ds['diameter_bnds'].values
#     N = ds['number_size_distribution'].values
#     Ntot = ds['total_number_concentration'].values

# # 1. bin widths in log space: should be nearly constant (~64 bins/decade)
# dlog = np.log10(b[:, 1]) - np.log10(b[:, 0])
# print('dlogDp min/max:', dlog.min(), dlog.max())

# # 2. edges should be geometric means of neighbouring diameters (per the file comment)
# print('edges ok:', np.allclose(b[1:, 0], np.sqrt(dp[:-1] * dp[1:]), rtol=1e-3))

# # 3. integral of dN/dlogDp vs. file total
# N_int = np.nansum(N * dlog, axis=1)
# ratio = N_int / Ntot
# print('integrated / file total: median', np.nanmedian(ratio),
#       '5-95%', np.nanpercentile(ratio, [5, 95]))

# %% ---- F26-style panels for all Local and all LRT plumes
# Run after the main script (uses load_flight, CAMPAIGN, draw_case).

def pooled_case(name):
    """Like case_stats, but pooling the selected scans of every flight in a group."""
    data = {k: [] for k in ("s", "u", "g")}
    dp, n_scans, flights = {}, 0, []

    for flight, scans in CAMPAIGN[name].items():
        F = load_flight(flight)
        scans = [i for i in scans
                 if 0 <= i < len(F["t_s0"]) and not np.isnan(F["N_s"][i]).all()]
        if not scans:
            continue
        n_scans += len(scans)
        flights.append(flight)
        data["s"].append(F["N_s"][scans])
        dp["s"] = F["dp_s"]

        for inst in ("u", "g"):                      # 1 Hz data inside the scan windows
            t = F[f"t_{inst}"]
            if t is None:
                continue
            m = np.zeros(t.size, dtype=bool)
            for i in scans:
                m |= (t >= F["t_s0"][i]) & (t <= F["t_s1"][i])
            if m.any():
                data[inst].append(F[f"N_{inst}"][m])
                dp[inst] = F[f"dp_{inst}"]

    out = dict(n_scans=n_scans, flights=flights, g_mean=None, n_grimm=0)
    for inst, blocks in data.items():
        if not blocks:
            continue
        Y = np.vstack(blocks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(Y, axis=0)
            std = np.nanstd(Y, axis=0)
        n = np.isfinite(Y).sum(axis=0)
        out[f"dp_{inst}"] = dp[inst]
        out[f"{inst}_mean"] = mean
        out[f"{inst}_sem"] = std / np.sqrt(np.maximum(n, 1))
        out["n_uhsas" if inst == "u" else "n_grimm" if inst == "g" else "n_smps"] = len(Y)
    return out


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for ax, tag, name in zip(axes, ["(a)", "(b)"], ["Local", "LRT"]):
    d = pooled_case(name)
    draw_case(ax, dict(tag=tag, d=d))

    # mode and number concentration from the mean SMPS distribution
    mode = d["dp_s"][np.nanargmax(d["s_mean"])]
    N = np.nansum(d["s_mean"] * np.gradient(np.log10(d["dp_s"])))
    ax.set_title(f"{name}: mode {mode:.0f} nm, N = {N:.0f} cm$^{{-3}}$ (SMPS)", fontsize=10)
    print(f"{name}: {d['n_scans']} scans from {', '.join(d['flights'])}; "
          f"mode = {mode:.0f} nm; N = {N:.0f} cm-3")

fig.suptitle("Mean aerosol number size distribution: Local vs LRT plumes")
fig.tight_layout()
plt.show()