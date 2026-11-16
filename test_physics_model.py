import numpy as np
import torch
from torch import nn
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# Load model definitions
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


ckpt = torch.load(BASE_DIR / "l15a1_physics_predictors.pt", weights_only=False)
fuel_model = FuelPhysicsMLP()
fuel_model.load_state_dict(ckpt["fuel_model"])
fuel_model.eval()

comb_model = CombustionPhysicsMLP()
comb_model.load_state_dict(ckpt["comb_model"])
comb_model.eval()

scaler_X_fuel = ckpt["scaler_X_fuel"]
scaler_X_comb = ckpt["scaler_X_comb"]
scaler_afr = ckpt["scaler_afr"]
scaler_trq = ckpt["scaler_trq"]

with torch.no_grad():
    # --- TEST 1: Fuel Sweep at 4800 RPM, 950 mbar, 30°C IAT ---
    print("=== TEST 1: FUEL SWEEP (4800 RPM / 950 mbar) ===")
    test_fuels = np.array([4500, 5000, 5500, 6000, 6500], dtype=float)
    f_in = np.column_stack([
        np.full(5, 4800),
        np.full(5, 950),
        np.full(5, 30.0),
        test_fuels,
    ])
    pred_afrs = scaler_afr.inverse_transform(
        fuel_model(torch.tensor(scaler_X_fuel.transform(f_in), dtype=torch.float32)).numpy()
    ).flatten()

    for fuel, afr in zip(test_fuels, pred_afrs):
        print(f"  Raw Fuel: {int(fuel)} -> Predicted AFR: {afr:.2f}")

    # --- TEST 2 & 3: Ignition Sweep at 4800 RPM, 950 mbar, 5600 Raw Fuel ---
    print("\n=== TEST 2 & 3: SPARK SWEEP (4800 RPM / 950 mbar / 30°C IAT) ===")
    test_sparks = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    c_in = np.column_stack([
        np.full(6, 4800),
        np.full(6, 950),
        np.full(6, 30.0),
        np.full(6, 5600),
        test_sparks,
    ])
    p_trq, p_k_logits = comb_model(
        torch.tensor(scaler_X_comb.transform(c_in), dtype=torch.float32)
    )
    pred_trqs = scaler_trq.inverse_transform(p_trq.numpy()).flatten()
    pred_k_probs = torch.sigmoid(p_k_logits).numpy().flatten() * 100.0

    for spark, trq, k_prob in zip(test_sparks, pred_trqs, pred_k_probs):
        print(f"  Ignition: {spark:4.1f}° -> Torque: {trq:6.2f} Nm | Knock Risk: {k_prob:5.1f}%")

    # --- TEST 4: Intake Air Temp (IAT) Heat Soak Check at 22° Spark ---
    print("\n=== TEST 4: IAT HEAT SOAK CHECK (4800 RPM / 950 mbar / 22° Spark) ===")
    test_iats = np.array([15.0, 30.0, 45.0, 60.0])
    iat_in = np.column_stack([
        np.full(4, 4800),
        np.full(4, 950),
        test_iats,
        np.full(4, 5600),
        np.full(4, 22.0),
    ])
    _, iat_k_logits = comb_model(
        torch.tensor(scaler_X_comb.transform(iat_in), dtype=torch.float32)
    )
    iat_k_probs = torch.sigmoid(iat_k_logits).numpy().flatten() * 100.0

    for iat, k_prob in zip(test_iats, iat_k_probs):
        print(f"  IAT: {iat:4.1f}°C -> Knock Risk: {k_prob:5.1f}%")