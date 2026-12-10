import os
import pandas as pd
import xarray as xr

# File path
base_dir = "/home/erthalcordeirol/Documents/SILEX"
smps_file = os.path.join(
    base_dir,
    "03_Data/SMPS/EUBURN_SILEX_SAFIRE-ATR42_CNRM_SMPS-Aerosol-size-distribution",
    "EUBURN_SILEX_SAFIRE-ATR42_CNRM_SMPS-Aerosol-size-distribution_L2_20250727_as250027_V2.nc",
)

with xr.open_dataset(smps_file, decode_cf=False) as ds:
    # Resolve time reference
    t_var = next((v for v in ["time", "TIME", "Time"] if v in ds.variables))
    units_str = ds[t_var].attrs.get("units", "")
    ref_str = units_str.split("since")[-1].replace("Z", "").strip()
    ref_dt = pd.to_datetime(ref_str)

    # Midpoints and bounds in seconds
    midpoints_s = ds[t_var].values
    bnds_s = ds["time_bnds"].values  # shape: (83, 2)

    scan_list = []
    for i in range(len(midpoints_s)):
        t_mid = ref_dt + pd.to_timedelta(midpoints_s[i], unit="s")
        t_start = ref_dt + pd.to_timedelta(bnds_s[i, 0], unit="s")
        t_end_full = ref_dt + pd.to_timedelta(bnds_s[i, 1], unit="s")
        t_end_active = t_start + pd.to_timedelta(120, unit="s")

        full_dur = (t_end_full - t_start).total_seconds()
        active_dur = (t_end_active - t_start).total_seconds()

        scan_list.append({
            "Scan_#": i,
            "Start_UTC": t_start.strftime("%H:%M:%S"),
            "Mid_UTC": t_mid.strftime("%H:%M:%S"),
            "Active_End (120s)": t_end_active.strftime("%H:%M:%S"),
            "Cycle_End (Full)": t_end_full.strftime("%H:%M:%S"),
            "Cycle_Dur_s": int(full_dur),
        })

df_scans = pd.DataFrame(scan_list)

# Display all rows
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)
print(df_scans)
