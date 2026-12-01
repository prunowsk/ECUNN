import pandas as pd
import numpy as np
from engine_sim import *

class DataPipeline:

    @staticmethod
    def process_real_hondata_log(
        csv_file_path, simulated_instance, downsample_step=10
    ):
        #Skip the 3 metadata lines at the top of the Hondata export
        df = pd.read_csv(csv_file_path, skiprows=3)
        df.columns = df.columns.str.strip()

        #Filter out frames using idle/cranking table since we are only focused on the driving tables
        df = df[df["RPM"] >= 1200].iloc[::downsample_step].copy()

        # Unit Conversions (US Standard -> Metric)
        # MAP is in inHg vacuum (e.g. -20.8). Convert to absolute mbar:
        # (inHg + 29.921 inHg atm) * 33.8639 mbar/inHg
        map_mbar = np.clip((df["MAP"].values + 29.921) * 33.8639, 120.0, 1050.0)

        # IAT is in Fahrenheit (e.g. 109.4). Convert to Celsius:
        iat_c = (df["IAT"].values - 32.0) * (5.0 / 9.0)

        rpm = df["RPM"].values
        actual_afr = df["AF"].values
        target_afr = df["AFCMD"].values
        ignition = df["IGN"].values
        knock_count = df["K.Count"].fillna(0).astype(int).values

        #Spatial Grid Lookups for Base Raw Fuel & Physical VE
        baseline_raw_fuel = np.array([
            simulated_instance.bilinear_interpolate_grid(
                simulated_instance.rpm_axis,
                simulated_instance.map_axis,
                simulated_instance.fuel_table,
                r,
                m,
            )
            for r, m in zip(rpm, map_mbar)
        ])

        true_ve = np.array([
            simulated_instance.bilinear_interpolate_grid(
                simulated_instance.rpm_axis,
                simulated_instance.map_axis,
                simulated_instance.base_ve_table,
                r,
                m,
            )
            for r, m in zip(rpm, map_mbar)
        ])

        #Apply Short-Term and Long-Term Fuel Trims (S.TRIM & L.TRIM)
        stft = df["S.TRIM"].fillna(0.0).values
        ltft = df["L.TRIM"].fillna(0.0).values
        effective_raw_fuel = baseline_raw_fuel * (1.0 + ((stft + ltft) / 100.0))

        # Proxy Torque Calculation (using simulator physics baseline)
        # log has an 'Act Trq' column, which reads 0 on older ECUs like the Fit,
        # so we compute the physics proxy here.
        base_torque = 110.0 * (map_mbar / 1000.0) * (true_ve / 0.85)

        processed_df = pd.DataFrame({
            "RPM": rpm.astype(int),
            "MAP_mbar": map_mbar.astype(int),
            "Target_AFR": np.round(target_afr, 2),
            "Intake_temp": np.round(iat_c, 1),
            "VE_Physical": np.round(true_ve, 3),
            "Hondata_Raw_Fuel": effective_raw_fuel.astype(int),
            "Ignition_Advance_Deg": np.round(ignition, 1),
            "Simulated_AFR": np.round(actual_afr, 2),
            "Simulated_Torque_Nm": np.round(base_torque, 2),
            "Knock_Count": knock_count,
        })

        return processed_df