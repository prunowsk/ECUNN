import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
from engine_sim import L15A1_sim
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

torch.manual_seed(42)
np.random.seed(42)

sim = L15A1_sim()

# Generate Static Training & Validation Sets ---
# Generating upfront avoids slow CPU simulation loops every epoch
print("Generating simulation datasets...")
train_raw = sim.generate_dataset(sample=100000)
val_raw = sim.generate_dataset(sample=15000)

# Fuel physics depends on airflow (RPM, MAP, IAT) and injected fuel (Hondata_Raw_Fuel)
fuel_features = ["RPM", "MAP_mbar", "Intake_temp", "Hondata_Raw_Fuel"]
# Combustion physics (Torque & Knock) also depends on Ignition_Advance_Deg
comb_features = ["RPM", "MAP_mbar", "Intake_temp", "Hondata_Raw_Fuel", "Ignition_Advance_Deg"]

scaler_X_comb = StandardScaler().fit(train_raw[comb_features].to_numpy())
scaler_X_fuel = StandardScaler().fit(train_raw[fuel_features].to_numpy())

scaler_afr = StandardScaler().fit(train_raw[["Simulated_AFR"]].to_numpy())
scaler_trq = StandardScaler().fit(train_raw[["Simulated_Torque_Nm"]].to_numpy())


class EnginePhysicsDataset(Dataset):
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
        # Binary target: 1.0 if knock occurred, 0.0 if clean
        self.y_knock = torch.tensor(
            (df["Knock_Count"].to_numpy() > 0).astype(np.float32).reshape(-1, 1)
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
        )


train_loader = DataLoader(EnginePhysicsDataset(train_raw), batch_size=256, shuffle=True)
val_loader = DataLoader(EnginePhysicsDataset(val_raw), batch_size=512, shuffle=False)


# Physics Predictor Architectures ---
class FuelPhysicsMLP(nn.Module):
    """Predicts resulting Air-Fuel Ratio (AFR) from airflow and raw Hondata fuel."""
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
    """Predicts Torque (Nm) and Knock Logits from engine state, fuel, and ignition."""
    def __init__(self, input_dim=5):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.torque_head = nn.Linear(64, 1)
        self.knock_head = nn.Linear(64, 1)  # Outputs raw logits for BCEWithLogitsLoss

    def forward(self, x):
        h = self.backbone(x)
        return self.torque_head(h), self.knock_head(h)


fuel_model = FuelPhysicsMLP()
comb_model = CombustionPhysicsMLP()

# Training Setup ---
num_epochs = 60
mse_loss = nn.MSELoss()
bce_loss = nn.BCEWithLogitsLoss()

fuel_opt = optim.AdamW(fuel_model.parameters(), lr=0.005, weight_decay=1e-4)
comb_opt = optim.AdamW(comb_model.parameters(), lr=0.005, weight_decay=1e-4)

fuel_sched = optim.lr_scheduler.CosineAnnealingLR(fuel_opt, T_max=num_epochs, eta_min=1e-5)
comb_sched = optim.lr_scheduler.CosineAnnealingLR(comb_opt, T_max=num_epochs, eta_min=1e-5)


def compute_rmse(y_true_t, y_pred_t, scaler):
    y_true = scaler.inverse_transform(y_true_t.cpu().numpy())
    y_pred = scaler.inverse_transform(y_pred_t.cpu().numpy())
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


for epoch in range(1, num_epochs + 1):
    fuel_model.train()
    comb_model.train()

    for x_f, x_c, y_afr, y_trq, y_knock in train_loader:
        # Train Fuel Physics Predictor
        fuel_opt.zero_grad()
        pred_afr = fuel_model(x_f)
        loss_f = mse_loss(pred_afr, y_afr)
        loss_f.backward()
        fuel_opt.step()

        # Train Combustion Physics Predictor (Torque + Knock)
        comb_opt.zero_grad()
        pred_trq, pred_knock_logits = comb_model(x_c)
        loss_trq = mse_loss(pred_trq, y_trq)
        loss_knock = bce_loss(pred_knock_logits, y_knock)
        loss_c = loss_trq + (0.5 * loss_knock)
        loss_c.backward()
        comb_opt.step()

    fuel_sched.step()
    comb_sched.step()

    if epoch % 10 == 0 or epoch == 1:
        fuel_model.eval()
        comb_model.eval()

        val_afr_t, val_afr_p = [], []
        val_trq_t, val_trq_p = [], []
        val_k_t, val_k_p = [], []

        with torch.no_grad():
            for x_f, x_c, y_afr, y_trq, y_knock in val_loader:
                val_afr_t.append(y_afr)
                val_afr_p.append(fuel_model(x_f))

                p_trq, p_k_logits = comb_model(x_c)
                val_trq_t.append(y_trq)
                val_trq_p.append(p_trq)
                val_k_t.append(y_knock)
                val_k_p.append(torch.sigmoid(p_k_logits))

        rmse_afr = compute_rmse(torch.cat(val_afr_t), torch.cat(val_afr_p), scaler_afr)
        rmse_trq = compute_rmse(torch.cat(val_trq_t), torch.cat(val_trq_p), scaler_trq)

        k_true = torch.cat(val_k_t)
        k_pred = (torch.cat(val_k_p) > 0.5).float()
        knock_acc = (k_true == k_pred).float().mean().item() * 100.0

        print(f"Epoch [{epoch:02d}/{num_epochs}] | LR: {fuel_sched.get_last_lr()[0]:.5f}")
        print(f"  Fuel Physics       -> Val RMSE: {rmse_afr:.4f} AFR")
        print(f"  Combustion Physics -> Torque RMSE: {rmse_trq:.3f} Nm | Knock Acc: {knock_acc:.2f}%\n")

fuel_model.eval()
comb_model.eval()

# Save models and scalers for table generation & real log fine-tuning
torch.save({
    "fuel_model": fuel_model.state_dict(),
    "comb_model": comb_model.state_dict(),
    "scaler_X_fuel": scaler_X_fuel,
    "scaler_X_comb": scaler_X_comb,
    "scaler_afr": scaler_afr,
    "scaler_trq": scaler_trq,
}, BASE_DIR / "l15a1_physics_predictors.pt")
print("Saved trained physics predictors and scalers to l15a1_physics_predictors.pt")