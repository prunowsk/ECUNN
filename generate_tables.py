from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from engine_sim import L15A1_sim

BASE_DIR = Path(__file__).resolve().parent


# --- 1. Model Architectures ---
class FuelPhysicsMLP(nn.Module):
    def __init__(self, input_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


class CombustionPhysicsMLP(nn.Module):
    def __init__(self, input_dim=5):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.torque_head = nn.Linear(64, 1)
        self.knock_head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.backbone(x)
        return self.torque_head(h), self.knock_head(h)


# --- 2. Load Real-World Calibrated Checkpoint ---
checkpoint = torch.load(BASE_DIR / "l15a1_calibrated_real.pt", weights_only=False)

fuel_model = FuelPhysicsMLP()
fuel_model.load_state_dict(checkpoint["fuel_model"])
fuel_model.eval()

comb_model = CombustionPhysicsMLP()
comb_model.load_state_dict(checkpoint["comb_model"])
comb_model.eval()

scaler_X_fuel = checkpoint["scaler_X_fuel"]
scaler_X_comb = checkpoint["scaler_X_comb"]
scaler_afr = checkpoint["scaler_afr"]
scaler_trq = checkpoint["scaler_trq"]


# --- 3. Target AFR Strategy by Manifold Pressure (MAP) ---
def get_target_afr(map_mbar):
    """Sets stoichiometric AFR at cruise and enriches smoothly under load."""
    if map_mbar <= 700:
        return 14.7
    elif map_mbar <= 850:
        return 13.8
    else:
        return 12.6


# --- 4. Table Solver & Safety Guardrails ---
def build_hondata_tables(
    sim_instance,
    ambient_iat_c=35.0,
    max_knock_prob=0.02,
    safety_timing_offset=-1.5,
):
    rpm_axis = sim_instance.rpm_axis
    map_axis = sim_instance.map_axis

    fuel_grid = np.zeros((len(rpm_axis), len(map_axis)), dtype=int)
    ign_grid = np.zeros((len(rpm_axis), len(map_axis)), dtype=float)

    # Candidate sweeps across raw Hondata units and ignition angles
    fuel_candidates = np.linspace(80, 7000, 1385)  # ~5-unit steps
    spark_candidates = np.linspace(5.0, 42.0, 149)  # 0.25-deg steps

    with torch.no_grad():
        for i, rpm in enumerate(rpm_axis):
            for j, map_mbar in enumerate(map_axis):
                target_afr = get_target_afr(map_mbar)

                # Step A: Solve for raw fuel value that hits Target AFR
                f_inputs = np.column_stack([
                    np.full_like(fuel_candidates, rpm),
                    np.full_like(fuel_candidates, map_mbar),
                    np.full_like(fuel_candidates, ambient_iat_c),
                    fuel_candidates,
                ])
                f_tensor = torch.tensor(
                    scaler_X_fuel.transform(f_inputs), dtype=torch.float32
                )
                pred_afr_scaled = fuel_model(f_tensor).numpy()
                pred_afr = scaler_afr.inverse_transform(pred_afr_scaled).flatten()

                best_fuel_idx = np.argmin(np.abs(pred_afr - target_afr))
                optimal_fuel = int(round(fuel_candidates[best_fuel_idx]))
                fuel_grid[i, j] = optimal_fuel

                # Step B: Solve for peak-torque ignition angle below knock threshold
                c_inputs = np.column_stack([
                    np.full_like(spark_candidates, rpm),
                    np.full_like(spark_candidates, map_mbar),
                    np.full_like(spark_candidates, ambient_iat_c),
                    np.full_like(spark_candidates, optimal_fuel),
                    spark_candidates,
                ])
                c_tensor = torch.tensor(
                    scaler_X_comb.transform(c_inputs), dtype=torch.float32
                )
                pred_trq_scaled, pred_knock_logits = comb_model(c_tensor)

                pred_trq = scaler_trq.inverse_transform(
                    pred_trq_scaled.numpy()
                ).flatten()
                knock_probs = torch.sigmoid(pred_knock_logits).numpy().flatten()

                safe_mask = knock_probs <= max_knock_prob
                if np.any(safe_mask):
                    safe_sparks = spark_candidates[safe_mask]
                    safe_trqs = pred_trq[safe_mask]
                    best_spark = safe_sparks[np.argmax(safe_trqs)]
                else:
                    best_spark = 5.0

                # Apply conservative safety timing offset before saving
                final_spark = np.clip(best_spark + safety_timing_offset, 5.0, 42.0)
                ign_grid[i, j] = round(float(final_spark), 1)

    fuel_df = pd.DataFrame(fuel_grid, index=rpm_axis, columns=map_axis)
    ign_df = pd.DataFrame(ign_grid, index=rpm_axis, columns=map_axis)
    return fuel_df, ign_df


if __name__ == "__main__":
    sim = L15A1_sim(custom_fuel_table_path=BASE_DIR / "current_fuel_table.csv")
    fuel_table_df, ign_table_df = build_hondata_tables(sim)

    # Calculate cell-by-cell delta (%) against your existing fuel map
    current_df = pd.DataFrame(
        sim.fuel_table, index=sim.rpm_axis, columns=sim.map_axis
    )
    pct_diff_df = ((fuel_table_df - current_df) / current_df.replace(0, np.nan)) * 100.0

    print("=== GENERATED HONDATA FUEL TABLE (RAW UNITS) ===")
    print(fuel_table_df.to_string())

    print("\n=== FUEL CHANGE VS CURRENT MAP (%) ===")
    print(pct_diff_df.round(1).to_string())

    print("\n=== GENERATED HONDATA IGNITION TABLE (DEG BTDC) ===")
    print(ign_table_df.to_string())

    # Export headerless comma-separated files matching current_fuel_table.csv
    fuel_table_df.to_csv(BASE_DIR / "generated_fuel_table.csv", header=False, index=False)
    ign_table_df.to_csv(BASE_DIR / "generated_ignition_table.csv", header=False, index=False)
    print("\nSaved generated_fuel_table.csv and generated_ignition_table.csv")
