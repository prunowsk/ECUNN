import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from engine_sim import L15A1_sim
from data_utils import DataPipeline
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# --- Model Definitions ---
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


# --- Load Pre-Trained Models & Scalers ---
ckpt = torch.load(BASE_DIR / "l15a1_physics_predictors.pt", weights_only=False)

fuel_model = FuelPhysicsMLP()
fuel_model.load_state_dict(ckpt["fuel_model"])

comb_model = CombustionPhysicsMLP()
comb_model.load_state_dict(ckpt["comb_model"])

scaler_X_fuel = ckpt["scaler_X_fuel"]
scaler_X_comb = ckpt["scaler_X_comb"]
scaler_afr = ckpt["scaler_afr"]
scaler_trq = ckpt["scaler_trq"]

# --- Load Real Datalog + Active Calibration Map ---
real_car_sim = L15A1_sim(custom_fuel_table_path=BASE_DIR / "current_fuel_table.csv")
real_df = DataPipeline.process_real_hondata_log(
    BASE_DIR / "fit_datalog.csv", real_car_sim, downsample_step=5
)

# Guardrail: strip out Deceleration Fuel Cut-Off (DFCO) & sensor spikes
real_df = real_df[
    (real_df["Simulated_AFR"] >= 10.0) & (real_df["Simulated_AFR"] <= 20.0)
].copy()
real_df["has_true_torque"] = 0.0  # Flag to mask out missing dyno torque

print(f"Loaded {len(real_df)} clean real-world frames after DFCO filtering.")

# Generate anchor simulation rows to prevent forgetting unvisited cells
anchor_count = int(len(real_df) * 0.3)
sim_df = real_car_sim.generate_dataset(sample=anchor_count)
sim_df["has_true_torque"] = 1.0
print("REAL DF AFR min/max:", real_df["Simulated_AFR"].min(), real_df["Simulated_AFR"].max())
print("SIM ANCHOR AFR min/max:", sim_df["Simulated_AFR"].min(), sim_df["Simulated_AFR"].max())
combined_df = (
    pd.concat([real_df, sim_df], ignore_index=True)
    .sample(frac=1.0, random_state=42)
    .reset_index(drop=True)
)

# --- PyTorch Dataset with Torque Masking ---
fuel_features = ["RPM", "MAP_mbar", "Intake_temp", "Hondata_Raw_Fuel"]
comb_features = ["RPM", "MAP_mbar", "Intake_temp", "Hondata_Raw_Fuel", "Ignition_Advance_Deg"]


class FineTuneDataset(Dataset):
    def __init__(self, df):
        self.X_fuel = torch.tensor(
            scaler_X_fuel.transform(df[fuel_features].to_numpy()), dtype=torch.float32
        )
        self.X_comb = torch.tensor(
            scaler_X_comb.transform(df[comb_features].to_numpy()), dtype=torch.float32
        )
        self.y_afr = torch.tensor(
            scaler_afr.transform(df[["Simulated_AFR"]].to_numpy()), dtype=torch.float32
        )
        self.y_trq = torch.tensor(
            scaler_trq.transform(df[["Simulated_Torque_Nm"]].to_numpy()), dtype=torch.float32
        )
        self.y_knock = torch.tensor(
            (df["Knock_Count"].to_numpy() > 0).astype(np.float32).reshape(-1, 1)
        )
        self.trq_mask = torch.tensor(
            df["has_true_torque"].to_numpy().astype(np.float32).reshape(-1, 1)
        )

    def __len__(self):
        return len(self.X_comb)

    def __getitem__(self, idx):
        return (
            self.X_fuel[idx],
            self.X_comb[idx],
            self.y_afr[idx],
            self.y_trq[idx],
            self.y_knock[idx],
            self.trq_mask[idx],
        )


dataset = FineTuneDataset(combined_df)
loader = DataLoader(dataset, batch_size=128, shuffle=True)

# --- Fine-Tuning Loop (Low Learning Rate) ---
mse_loss = nn.MSELoss()
bce_loss = nn.BCEWithLogitsLoss()

fuel_opt = optim.AdamW(fuel_model.parameters(), lr=0.0005, weight_decay=1e-4)
comb_opt = optim.AdamW(comb_model.parameters(), lr=0.0005, weight_decay=1e-4)

epochs = 15
for epoch in range(1, epochs + 1):
    fuel_model.train()
    comb_model.train()
    total_f_loss, total_c_loss = 0.0, 0.0

    for x_f, x_c, y_afr, y_trq, y_knock, trq_mask in loader:
        # Update Fuel Physics Predictor on real AFR + anchor data
        fuel_opt.zero_grad()
        loss_f = mse_loss(fuel_model(x_f), y_afr)
        loss_f.backward()
        fuel_opt.step()

        # Update Combustion Physics Predictor (masking torque loss on real rows)
        comb_opt.zero_grad()
        pred_trq, pred_k_logits = comb_model(x_c)

        # Compute torque MSE only on anchor rows where true torque exists
        masked_trq_sq_err = ((pred_trq - y_trq) ** 2) * trq_mask
        loss_trq = masked_trq_sq_err.sum() / torch.clamp(trq_mask.sum(), min=1.0)

        loss_knock = bce_loss(pred_k_logits, y_knock)
        loss_c = loss_trq + (0.5 * loss_knock)
        loss_c.backward()
        comb_opt.step()

        total_f_loss += loss_f.item()
        total_c_loss += loss_c.item()

    if epoch % 3 == 0 or epoch == 1:
        fuel_model.eval()
        comb_model.eval()

        with torch.no_grad():
            # 1. Physical AFR RMSE across all rows
            pred_afr_scaled = fuel_model(dataset.X_fuel).numpy()
            true_afr_real = scaler_afr.inverse_transform(dataset.y_afr.numpy())
            pred_afr_real = scaler_afr.inverse_transform(pred_afr_scaled)
            rmse_afr = np.sqrt(np.mean((true_afr_real - pred_afr_real) ** 2))

            # 2. Physical Torque RMSE (only on rows with valid ground-truth torque)
            pred_trq_scaled, pred_k_logits = comb_model(dataset.X_comb)
            true_trq_real = scaler_trq.inverse_transform(dataset.y_trq.numpy())
            pred_trq_real = scaler_trq.inverse_transform(pred_trq_scaled.numpy())

            valid_trq_idx = dataset.trq_mask.numpy().flatten() == 1.0
            rmse_trq = np.sqrt(
                np.mean((true_trq_real[valid_trq_idx] - pred_trq_real[valid_trq_idx]) ** 2)
            )

            # 3. Knock Classification Accuracy
            k_preds = (torch.sigmoid(pred_k_logits) > 0.5).float()
            knock_acc = (k_preds == dataset.y_knock).float().mean().item() * 100.0

        print(f"Fine-Tune Epoch [{epoch:02d}/{epochs}]")
        print(
            f"  Fuel Model -> Scaled MSE: {total_f_loss/len(loader):.5f} | "
            f"Physical RMSE: {rmse_afr:.4f} AFR"
        )
        print(
            f"  Comb Model -> Comb Loss:  {total_c_loss/len(loader):.5f} | "
            f"Torque RMSE: {rmse_trq:.3f} Nm | Knock Acc: {knock_acc:.2f}%\n"
        )

# Save calibrated real-world checkpoint
torch.save({
    "fuel_model": fuel_model.state_dict(),
    "comb_model": comb_model.state_dict(),
    "scaler_X_fuel": scaler_X_fuel,
    "scaler_X_comb": scaler_X_comb,
    "scaler_afr": scaler_afr,
    "scaler_trq": scaler_trq,
}, BASE_DIR / "l15a1_calibrated_real.pt")
print("Saved real-world calibrated models to l15a1_calibrated_real.pt")