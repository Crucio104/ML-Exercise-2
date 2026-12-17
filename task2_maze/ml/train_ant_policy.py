"""
Training, hyperparameter search e confronto modelli per l'andatura dell'Ant (Task 2 - ML).
Dataset: ML2026_ant_walk_dataset.npz (124,615 step, 1,000 episodi, 28 feature -> 8 torque).
Split rigoroso per episodio (70% train / 15% val / 15% test).
"""

import csv
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


class AntMLP(nn.Module):
    def __init__(self, in_dim: int = 28, hidden_dims: tuple[int, ...] = (256, 256), out_dim: int = 8, activation: str = "tanh"):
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
    epochs: int = 45,
    batch_size: int = 512,
    patience: int = 7,
) -> tuple[AntMLP, float, float]:
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    model = AntMLP(X_tr.shape[1], hidden_dims, y_tr.shape[1], activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    tr_ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float())
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.from_numpy(X_va).float()
    y_va_t = torch.from_numpy(y_va).float()

    best_val_mse = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in tr_loader:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_mse = float(loss_fn(model(X_va_t), y_va_t).item())

        if val_mse < best_val_mse - 1e-6:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_val_mse, train_time


def main() -> None:
    d = dict(np.load("ML2026_ant_walk_dataset.npz"))
    X = d["observations"].astype(np.float32)
    y = d["actions"].astype(np.float32)
    episodes = d["episode"]

    n_eps = len(np.unique(episodes))
    n_succ = int(d["episode_success"].sum())
    n_fall = int(d["episode_fallen"].sum())
    print(f"Dataset: {len(X)} step, {n_eps} episodi ({n_succ} successi, {n_fall} cadute)", flush=True)

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(gss1.split(X, y, groups=episodes))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(gss2.split(X[temp_idx], y[temp_idx], groups=episodes[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    print(
        f"Split per episodi -> Train: {len(np.unique(episodes[train_idx]))} ep ({len(train_idx)} step), "
        f"Val: {len(np.unique(episodes[val_idx]))} ep ({len(val_idx)} step), "
        f"Test: {len(np.unique(episodes[test_idx]))} ep ({len(test_idx)} step)",
        flush=True,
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

    # 1. Ridge baseline
    t0 = time.perf_counter()
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_tr, y_tr)
    t_r = time.perf_counter() - t0
    va_m = eval_metrics(y_va, ridge.predict(X_va))
    te_m = eval_metrics(y_te, ridge.predict(X_te))
    row = {"model": "Ridge(alpha=1.0)", "train_time_s": round(t_r, 3),
           "val_mse": round(va_m["mse"], 5), "val_r2": round(va_m["r2"], 4),
           "test_mse": round(te_m["mse"], 5), "test_mae": round(te_m["mae"], 4), "test_r2": round(te_m["r2"], 4)}
    results.append(row)
    print(f"Done {row['model']:34s} | test_mse={row['test_mse']:.5f} | R2={row['test_r2']:.4f}", flush=True)

    # 2. HistGradientBoosting (2 configs)
    for max_depth, lr_gb in [(6, 0.1), (10, 0.08)]:
        name = f"HistGBR(depth={max_depth},lr={lr_gb})"
        t0 = time.perf_counter()
        hgb = MultiOutputRegressor(HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=lr_gb, max_iter=200, random_state=SEED))
        hgb.fit(X_tr, y_tr)
        t_h = time.perf_counter() - t0
        va_m = eval_metrics(y_va, hgb.predict(X_va))
        te_m = eval_metrics(y_te, hgb.predict(X_te))
        row = {"model": name, "train_time_s": round(t_h, 3),
               "val_mse": round(va_m["mse"], 5), "val_r2": round(va_m["r2"], 4),
               "test_mse": round(te_m["mse"], 5), "test_mae": round(te_m["mae"], 4), "test_r2": round(te_m["r2"], 4)}
        results.append(row)
        print(f"Done {name:34s} | test_mse={row['test_mse']:.5f} | R2={row['test_r2']:.4f}", flush=True)

    # 3. PyTorch MLP hyperparameter search
    mlp_configs = [
        ((128, 128), "tanh", 1e-3),
        ((256, 256), "tanh", 1e-3),
        ((256, 256), "relu", 1e-3),
        ((256, 128, 64), "tanh", 1e-3),
        ((512, 256, 128), "relu", 5e-4),
    ]
    for hidden, act, lr in mlp_configs:
        name = f"MLP({hidden},{act},lr={lr})"
        mlp, val_mse, t_m = train_mlp(X_tr, y_tr, X_va, y_va, hidden, act, lr)
        with torch.no_grad():
            va_pred = mlp(torch.from_numpy(X_va).float()).numpy()
            te_pred = mlp(torch.from_numpy(X_te).float()).numpy()
        va_m = eval_metrics(y_va, va_pred)
        te_m = eval_metrics(y_te, te_pred)
        row = {"model": name, "train_time_s": round(t_m, 3),
               "val_mse": round(va_m["mse"], 5), "val_r2": round(va_m["r2"], 4),
               "test_mse": round(te_m["mse"], 5), "test_mae": round(te_m["mae"], 4), "test_r2": round(te_m["r2"], 4)}
        results.append(row)
        print(f"Done {name:34s} | test_mse={row['test_mse']:.5f} | R2={row['test_r2']:.4f} | t={t_m:.1f}s", flush=True)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_model = (mlp, hidden, act)
            best_model_name = name

    res_dir = Path("task2_maze/results")
    plot_dir = res_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / "ml_ant_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Plot in English
    df = pd.DataFrame(results).sort_values("test_mse", ascending=True).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    y_pos = np.arange(len(df))
    colors = ["#2ca02c" if i == 0 else "#1f77b4" for i in range(len(df))]
    ax1.barh(y_pos, df["test_mse"], color=colors)
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df["model"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Test MSE (log scale)")
    ax1.set_title("Task 2 ML: Ant Walk Test Set Error (MSE)")
    ax1.grid(alpha=0.3, axis="x", which="both")

    ax2.barh(y_pos, df["train_time_s"], color="#ff7f0e")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Training Time (s)")
    ax2.set_title("Training Time")
    ax2.grid(alpha=0.3, axis="x")

    fig.tight_layout()
    fig.savefig(plot_dir / "ml_ant_comparison.png", dpi=300)
    plt.close(fig)

    ml_dir = Path("task2_maze/ml")
    ml_dir.mkdir(parents=True, exist_ok=True)
    mlp_obj, hidden, act = best_model
    torch.save({
        "state_dict": mlp_obj.state_dict(),
        "hidden_dims": hidden,
        "activation": act,
        "in_dim": X.shape[1],
        "out_dim": y.shape[1],
        "model_name": best_model_name,
    }, ml_dir / "best_ant_mlp.pt")
    with open(ml_dir / "ant_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print(f"\nSalvato miglior modello ({best_model_name}) in task2_maze/ml/best_ant_mlp.pt", flush=True)


if __name__ == "__main__":
    main()
