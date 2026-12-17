"""
Training, hyperparameter search e confronto modelli per la policy di spinta (Task 1 - ML).
Dataset: ML2026_diffdrive_push_dataset.npz
Split rigoroso per episodio (70% train / 15% val / 15% test) per evitare data leakage.
"""

import csv
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
FEATURE_NAMES = [
    "robot_box_dist",
    "robot_box_heading",
    "box_target_dist",
    "box_target_heading",
    "box_mass",
    "box_friction",
]
ACTION_NAMES = ["vel_left_wheel", "vel_right_wheel"]


class PushMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...], out_dim: int = 2, activation: str = "relu"):
        super().__init__()
        act_cls = nn.ReLU if activation == "relu" else nn.Tanh
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(act_cls())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden_dims: tuple[int, ...],
    activation: str,
    lr: float,
    epochs: int = 40,
    batch_size: int = 512,
    patience: int = 6,
) -> tuple[PushMLP, float, float]:
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    model = PushMLP(X_tr.shape[1], hidden_dims, y_tr.shape[1], activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    tr_ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float())
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.from_numpy(X_va).float().to(device)
    y_va_t = torch.from_numpy(y_va).float().to(device)

    best_val_mse = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_mse = float(loss_fn(model(X_va_t), y_va_t).item())

        if val_mse < best_val_mse - 1e-6:
            best_val_mse = val_mse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu()
    model.eval()
    return model, best_val_mse, train_time


def main() -> None:
    d = dict(np.load("ML2026_diffdrive_push_dataset.npz"))
    X = d["observations"].astype(np.float32)
    y = d["actions"].astype(np.float32)
    episodes = d["episode"]

    n_eps = len(np.unique(episodes))
    n_succ = int(d["episode_success"].sum())
    print(f"Dataset: {len(X)} step, {n_eps} episodi ({n_succ} successi, {n_eps - n_succ} fallimenti)")

    # Split per episodio: 70% train, 15% val, 15% test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(gss1.split(X, y, groups=episodes))

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(gss2.split(X[temp_idx], y[temp_idx], groups=episodes[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    print(
        f"Split per episodi -> Train: {len(np.unique(episodes[train_idx]))} ep ({len(train_idx)} step), "
        f"Val: {len(np.unique(episodes[val_idx]))} ep ({len(val_idx)} step), "
        f"Test: {len(np.unique(episodes[test_idx]))} ep ({len(test_idx)} step)"
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[train_idx])
    X_va = scaler.transform(X[val_idx])
    X_te = scaler.transform(X[test_idx])
    y_tr, y_va, y_te = y[train_idx], y[val_idx], y[test_idx]

    results = []
    best_model = None
    best_model_name = ""
    best_val_mse = float("inf")

    # 1. Baseline lineare: Ridge Regression
    t0 = time.perf_counter()
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_tr, y_tr)
    t_ridge = time.perf_counter() - t0
    va_m = eval_metrics(y_va, ridge.predict(X_va))
    te_m = eval_metrics(y_te, ridge.predict(X_te))
    results.append({"model": "Ridge(alpha=1.0)", "train_time_s": round(t_ridge, 3),
                    "val_mse": round(va_m["mse"], 5), "val_r2": round(va_m["r2"], 4),
                    "test_mse": round(te_m["mse"], 5), "test_mae": round(te_m["mae"], 4), "test_r2": round(te_m["r2"], 4)})

    # 2. Tree-based: HistGradientBoostingRegressor
    for max_depth, lr_gb in [(6, 0.1), (10, 0.08)]:
        name = f"HistGBR(depth={max_depth},lr={lr_gb})"
        t0 = time.perf_counter()
        hgb = MultiOutputRegressor(HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=lr_gb, max_iter=300, random_state=SEED))
        hgb.fit(X_tr, y_tr)
        t_hgb = time.perf_counter() - t0
        va_m = eval_metrics(y_va, hgb.predict(X_va))
        te_m = eval_metrics(y_te, hgb.predict(X_te))
        results.append({"model": name, "train_time_s": round(t_hgb, 3),
                        "val_mse": round(va_m["mse"], 5), "val_r2": round(va_m["r2"], 4),
                        "test_mse": round(te_m["mse"], 5), "test_mae": round(te_m["mae"], 4), "test_r2": round(te_m["r2"], 4)})

    # 3. Random Forest
    t0 = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=80, max_depth=16, n_jobs=-1, random_state=SEED)
    rf.fit(X_tr, y_tr)
    t_rf = time.perf_counter() - t0
    va_m = eval_metrics(y_va, rf.predict(X_va))
    te_m = eval_metrics(y_te, rf.predict(X_te))
    results.append({"model": "RandomForest(n=80,depth=16)", "train_time_s": round(t_rf, 3),
                    "val_mse": round(va_m["mse"], 5), "val_r2": round(va_m["r2"], 4),
                    "test_mse": round(te_m["mse"], 5), "test_mae": round(te_m["mae"], 4), "test_r2": round(te_m["r2"], 4)})

    # 4. PyTorch MLP hyperparameter search
    mlp_configs = [
        ((64, 64), "relu", 1e-3),
        ((128, 128), "relu", 1e-3),
        ((256, 128, 64), "relu", 1e-3),
        ((128, 128), "tanh", 1e-3),
        ((256, 128, 64), "relu", 3e-4),
    ]
    for hidden, act, lr in mlp_configs:
        name = f"MLP({hidden},{act},lr={lr})"
        mlp, val_mse, t_mlp = train_mlp(X_tr, y_tr, X_va, y_va, hidden, act, lr)
        with torch.no_grad():
            va_pred = mlp(torch.from_numpy(X_va).float()).numpy()
            te_pred = mlp(torch.from_numpy(X_te).float()).numpy()
        va_m = eval_metrics(y_va, va_pred)
        te_m = eval_metrics(y_te, te_pred)
        results.append({"model": name, "train_time_s": round(t_mlp, 3),
                        "val_mse": round(va_m["mse"], 5), "val_r2": round(va_m["r2"], 4),
                        "test_mse": round(te_m["mse"], 5), "test_mae": round(te_m["mae"], 4), "test_r2": round(te_m["r2"], 4)})
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_model = (mlp, hidden, act)
            best_model_name = name

    # Salva risultati
    res_dir = Path("task1_sokoban/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / "ml_push_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n=== Risultati Confronto Modelli (Task 1 - Push Policy) ===")
    for r in sorted(results, key=lambda x: x["val_mse"]):
        print(f"{r['model']:32s} | val_mse={r['val_mse']:.5f} | test_mse={r['test_mse']:.5f} | test_R2={r['test_r2']:.4f} | t={r['train_time_s']:.2f}s")

    # Salva miglior MLP + scaler
    ml_dir = Path("task1_sokoban/ml")
    ml_dir.mkdir(parents=True, exist_ok=True)
    mlp_obj, hidden, act = best_model
    torch.save({
        "state_dict": mlp_obj.state_dict(),
        "hidden_dims": hidden,
        "activation": act,
        "in_dim": X.shape[1],
        "out_dim": y.shape[1],
        "model_name": best_model_name,
    }, ml_dir / "best_push_mlp.pt")
    with open(ml_dir / "push_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f"\nSalvato miglior modello ({best_model_name}) in task1_sokoban/ml/best_push_mlp.pt")


if __name__ == "__main__":
    main()
