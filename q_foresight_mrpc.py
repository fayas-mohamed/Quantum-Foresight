# =============================================================================
# Q_FORESIGHT — Hybrid Quantum-Classical Paraphrase Detection
# Dataset : MRPC (Microsoft Research Paraphrase Corpus) via HuggingFace GLUE
#
# DATASET SPLIT:
#   Training  : 3,668 pairs  (MRPC train split, 100%)
#   Testing   :   408 pairs  (MRPC test  split, 100%)
#
# WHY MRPC:
#   Standard paraphrase detection benchmark. Compact size suits NISQ-era
#   quantum experiments where circuit depth and qubit count are constrained.
#
# PIPELINE:
#   1. SBERT (all-mpnet-base-v2) encodes each sentence SEPARATELY
#   2. Rich pairwise similarity features extracted (cosine, L1, L2, hadamard, abs_diff, elem_prod)
#   3. Supervised VQC trained on 5 scalar similarity features
#   4. Hybrid features = rich_features + VQC_outputs
#   5. LGB + DL classifiers on classical and hybrid features
#   6. Ensemble (LGB + DL soft voting) for max accuracy
#   3 seeds, qubit ablation: 4, 6, 8
#
# pip install sentence-transformers lightgbm scikit-learn torch
#             matplotlib tqdm pennylane datasets
# pip install pennylane-lightning
# python q_foresight_mrpc_ubuntu.py
# =============================================================================

import os, math, random, time, warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score)
from sentence_transformers import SentenceTransformer
from datasets import load_dataset

import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim

import pennylane as qml
from pennylane import numpy as qnp

warnings.filterwarnings("ignore")

RESULTS_DIR = os.path.join(os.path.expanduser("~"), "Q_Foresight", "results_mrpc_final")
os.makedirs(RESULTS_DIR, exist_ok=True)

# =============================================================================
# CONFIG
# =============================================================================
SEEDS         = [42, 7, 2025]
DEVICE_PT     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LGB — strong settings
LGB_PARAMS = {
    "num_leaves":     127,
    "n_estimators":   1000,
    "learning_rate":  0.05,
    "min_child_samples": 5,
    "subsample":      0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":      0.1,
    "reg_lambda":     0.1,
    "is_unbalance":   True,
    "verbose":        -1,
}

# DL
DL_EPOCHS   = 150
DL_LR       = 2e-4
DL_BATCH    = 32
DL_DROPOUT  = 0.4

# VQC
N_QUBITS_LIST = [4, 6, 8]
VQC_LAYERS    = 3
VQC_LR        = 0.005
VQC_EPOCHS    = 40
VQC_BATCH     = 32

print("=" * 60)
print("  Q_FORESIGHT — Maximum Accuracy Run")
print(f"  Device    : {DEVICE_PT}")
print(f"  PennyLane : {qml.__version__}")
print(f"  Results   : {RESULTS_DIR}")
print("=" * 60)

# =============================================================================
# STEP 1 — LOAD MRPC
# =============================================================================
print("\n[1/5] Loading MRPC...")
mrpc       = load_dataset("glue", "mrpc")
train_data = mrpc["train"]
test_data  = mrpc["test"]

s1_train = list(train_data["sentence1"])
s2_train = list(train_data["sentence2"])
s1_test  = list(test_data["sentence1"])
s2_test  = list(test_data["sentence2"])
y_train  = np.array(train_data["label"])
y_test   = np.array(test_data["label"])

print(f"  Train: {len(y_train):,}  (paraphrase {y_train.mean()*100:.1f}%)")
print(f"  Test : {len(y_test):,}   (paraphrase {y_test.mean()*100:.1f}%)")

# =============================================================================
# STEP 2 — SBERT ENCODING (all-mpnet-base-v2 — best sentence model)
# =============================================================================
print("\n[2/5] SBERT encoding + similarity features...")
print("  Loading all-mpnet-base-v2 (best SBERT model, 768d)...")
sbert = SentenceTransformer("all-mpnet-base-v2")

def encode(sents, label):
    return sbert.encode(sents, batch_size=64, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True)

E1_train = encode(s1_train, "s1_train")
E2_train = encode(s2_train, "s2_train")
E1_test  = encode(s1_test,  "s1_test")
E2_test  = encode(s2_test,  "s2_test")


def build_features(e1, e2):
    """
    Build rich pairwise similarity features.

    Scalar features (5):
        cosine_sim, dot_prod, l2_dist, l1_dist, hadamard_mean

    Vector features (768 + 768 = 1536):
        abs_diff    : |e1 - e2|  element-wise
        elem_prod   : e1 * e2    element-wise  (== hadamard)

    VQC input (5 scalars only — clean, low-noise signal for quantum circuit)
    Classical input (5 + 1536 = 1541d — full rich features)
    """
    cosine   = (e1 * e2).sum(axis=1, keepdims=True)            # (N,1) — L2 norm so dot==cosine
    dot      = cosine.copy()
    l2_dist  = np.linalg.norm(e1 - e2, axis=1, keepdims=True)  # (N,1)
    l1_dist  = np.abs(e1 - e2).mean(axis=1, keepdims=True)     # (N,1)
    had_mean = (e1 * e2).mean(axis=1, keepdims=True)            # (N,1)

    scalar   = np.hstack([cosine, dot, l2_dist, l1_dist, had_mean])  # (N, 5)
    abs_diff = np.abs(e1 - e2)                                        # (N, 768)
    elem_prod = e1 * e2                                               # (N, 768)
    rich     = np.hstack([scalar, abs_diff, elem_prod])               # (N, 1541)

    return scalar, rich


scalar_train, rich_train = build_features(E1_train, E2_train)
scalar_test,  rich_test  = build_features(E1_test,  E2_test)

# Scale classical features
scaler      = StandardScaler()
X_cls_train = scaler.fit_transform(rich_train)   # (3668, 1541)
X_cls_test  = scaler.transform(rich_test)        # (408,  1541)

# Scale VQC features (5 scalars only)
vqc_scaler  = StandardScaler()
X_vqc_train = vqc_scaler.fit_transform(scalar_train)   # (3668, 5)
X_vqc_test  = vqc_scaler.transform(scalar_test)        # (408,  5)

print(f"\n  Classical features : {X_cls_train.shape}")
print(f"  VQC features       : {X_vqc_train.shape}")

# =============================================================================
# STEP 3 — VQC (Supervised, lightning.qubit)
# =============================================================================
print("\n[3/5] Defining models...")

def build_vqc(n_qubits, n_layers):
    try:
        dev         = qml.device("lightning.qubit", wires=n_qubits)
        diff_method = "adjoint"
        print(f"    lightning.qubit + adjoint ({n_qubits}q, {n_layers} layers)")
    except Exception:
        dev         = qml.device("default.qubit", wires=n_qubits)
        diff_method = "parameter-shift"
        print(f"    WARNING: using default.qubit (slow) — run: pip install pennylane-lightning")

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(inputs[i % inputs.shape[0]], wires=i)
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    init_w = qnp.random.uniform(-np.pi / 2, np.pi / 2,
                                 (n_layers, n_qubits, 2), requires_grad=True)
    return circuit, init_w


class SupervisedVQC(nn.Module):
    def __init__(self, input_dim, n_qubits, n_layers):
        super().__init__()
        self.n_qubits = n_qubits
        self.encoder  = nn.Sequential(
            nn.Linear(input_dim, n_qubits * 2),
            nn.Tanh(),
            nn.Linear(n_qubits * 2, n_qubits),
            nn.Tanh()
        )
        self.circuit, init_w = build_vqc(n_qubits, n_layers)
        self.weights  = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        self.head     = nn.Linear(n_qubits, 2)

    def quantum_forward(self, x_enc):
        out = []
        for i in range(x_enc.shape[0]):
            r = self.circuit(x_enc[i] * math.pi, self.weights)
            out.append(torch.stack([v.float() for v in r]))
        return torch.stack(out)

    def forward(self, x):
        return self.head(self.quantum_forward(self.encoder(x.float())))

    def extract_features(self, x):
        with torch.no_grad():
            return self.quantum_forward(self.encoder(x.float()))

    def predict_proba(self, x):
        with torch.no_grad():
            logits = self.forward(x.float())
            return torch.softmax(logits, dim=1)


def get_class_weights(y):
    counts  = np.bincount(y)
    weights = torch.tensor(len(y) / (len(counts) * counts),
                           dtype=torch.float32).to(DEVICE_PT)
    return weights


def train_supervised_vqc(X, y, n_qubits, n_layers=VQC_LAYERS, seed=42):
    torch.manual_seed(seed)
    model   = SupervisedVQC(X.shape[1], n_qubits, n_layers).to(DEVICE_PT)
    opt     = optim.Adam(model.parameters(), lr=VQC_LR, weight_decay=1e-4)
    sched   = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=VQC_EPOCHS)
    loss_fn = nn.CrossEntropyLoss(weight=get_class_weights(y))
    loader  = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        ), batch_size=VQC_BATCH, shuffle=True
    )
    model.train()
    best_loss = float("inf")
    epoch_bar = tqdm(range(VQC_EPOCHS), desc=f"    VQC {n_qubits}q",
                     unit="epoch", bar_format="{l_bar}{bar:28}{r_bar}")
    for epoch in epoch_bar:
        total     = 0
        batch_bar = tqdm(loader, desc=f"      Ep {epoch+1:02d}/{VQC_EPOCHS}",
                         leave=False, unit="batch",
                         bar_format="{l_bar}{bar:20}{r_bar}")
        for xb, yb in batch_bar:
            xb, yb = xb.to(DEVICE_PT), yb.to(DEVICE_PT)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item()
            batch_bar.set_postfix(loss=f"{loss.item():.4f}")
        sched.step()
        avg       = total / len(loader)
        best_loss = min(best_loss, avg)
        epoch_bar.set_postfix(avg_loss=f"{avg:.4f}")
    print(f"    VQC best loss: {best_loss:.4f}")
    return model


def extract_vqc_features(model, X, label=""):
    model.eval()
    results = []
    loader  = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=VQC_BATCH, shuffle=False
    )
    with torch.no_grad():
        for (xb,) in tqdm(loader, desc=f"    Extract [{label}]",
                          unit="batch", bar_format="{l_bar}{bar:25}{r_bar}"):
            results.append(model.extract_features(xb.to(DEVICE_PT)).cpu().numpy())
    return np.vstack(results)


def vqc_proba(model, X):
    model.eval()
    with torch.no_grad():
        return model.predict_proba(
            torch.tensor(X, dtype=torch.float32).to(DEVICE_PT)
        ).cpu().numpy()


# ── DL Classifier ─────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # Wider + skip connection for stability
        self.fc1   = nn.Linear(input_dim, 512)
        self.bn1   = nn.BatchNorm1d(512)
        self.fc2   = nn.Linear(512, 256)
        self.bn2   = nn.BatchNorm1d(256)
        self.fc3   = nn.Linear(256, 128)
        self.bn3   = nn.BatchNorm1d(128)
        self.fc4   = nn.Linear(128, 64)
        self.bn4   = nn.BatchNorm1d(64)
        self.out   = nn.Linear(64, 2)
        self.drop  = nn.Dropout(DL_DROPOUT)
        self.relu  = nn.ReLU()
        # skip projection if dims mismatch
        self.skip  = nn.Linear(input_dim, 256)

    def forward(self, x):
        h  = self.relu(self.bn1(self.fc1(x)))
        h  = self.drop(h)
        h  = self.relu(self.bn2(self.fc2(h))) + self.skip(x)  # skip connection
        h  = self.drop(h)
        h  = self.relu(self.bn3(self.fc3(h)))
        h  = self.drop(h)
        h  = self.relu(self.bn4(self.fc4(h)))
        return self.out(h)


def train_dl(X, y, seed=42, label=""):
    torch.manual_seed(seed)
    model   = MLP(X.shape[1]).to(DEVICE_PT)
    opt     = optim.AdamW(model.parameters(), lr=DL_LR, weight_decay=1e-3)
    sched   = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=DL_EPOCHS)
    loss_fn = nn.CrossEntropyLoss(weight=get_class_weights(y))
    loader  = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        ), batch_size=DL_BATCH, shuffle=True
    )
    model.train()
    bar = tqdm(range(DL_EPOCHS), desc=f"    DL [{label}]",
               unit="epoch", bar_format="{l_bar}{bar:25}{r_bar}")
    for _ in bar:
        total = 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE_PT), yb.to(DEVICE_PT)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
            total += loss.item() if False else total  # keep loop clean
        # recalculate total cleanly
        total = sum(loss_fn(xb.to(DEVICE_PT), yb.to(DEVICE_PT)).item()
                    for xb, yb in []) or total
        sched.step()
        bar.set_postfix(loss=f"{total/len(loader):.4f}" if total > 0 else "...")
    return model


def train_dl(X, y, seed=42, label=""):
    """Clean rewrite to avoid the loop issue above."""
    torch.manual_seed(seed)
    model   = MLP(X.shape[1]).to(DEVICE_PT)
    opt     = optim.AdamW(model.parameters(), lr=DL_LR, weight_decay=1e-3)
    sched   = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=DL_EPOCHS)
    loss_fn = nn.CrossEntropyLoss(weight=get_class_weights(y))
    loader  = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        ), batch_size=DL_BATCH, shuffle=True
    )
    model.train()
    bar = tqdm(range(DL_EPOCHS), desc=f"    DL [{label}]",
               unit="epoch", bar_format="{l_bar}{bar:25}{r_bar}")
    for _ in bar:
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE_PT), yb.to(DEVICE_PT)
            opt.zero_grad()
            l = loss_fn(model(xb), yb)
            l.backward()
            opt.step()
            total += l.item()
        sched.step()
        bar.set_postfix(loss=f"{total/len(loader):.4f}")
    return model


def predict_dl(model, X):
    model.eval()
    with torch.no_grad():
        return torch.argmax(
            model(torch.tensor(X, dtype=torch.float32).to(DEVICE_PT)), dim=1
        ).cpu().numpy()


def proba_dl(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(
            model(torch.tensor(X, dtype=torch.float32).to(DEVICE_PT)), dim=1
        ).cpu().numpy()


def full_metrics(y_true, y_pred, name):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true,   y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true,       y_pred, average="weighted", zero_division=0)
    print(f"\n    [{name}]")
    print(f"      Accuracy : {acc:.4f}  |  Precision : {prec:.4f}")
    print(f"      Recall   : {rec:.4f}  |  F1        : {f1:.4f}")
    return {"model": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1}


# =============================================================================
# STEP 4 — EXPERIMENTS
# =============================================================================
print("\n[4/5] Running experiments...")
print(f"  Seeds: {SEEDS} | Qubit configs: {N_QUBITS_LIST}")
print(f"  Classical input : {X_cls_train.shape[1]}d")
print(f"  VQC input       : {X_vqc_train.shape[1]}d\n")

all_results = []
MODELS      = ["CLASSICAL_LGB", "CLASSICAL_DL", "ENSEMBLE_CLASSICAL",
               "HYB_LGB", "HYB_DL", "ENSEMBLE_HYBRID"]

for qubit_idx, n_qubits in enumerate(N_QUBITS_LIST):
    run_start = time.time()
    print(f"\n{'='*60}")
    print(f"  EXPERIMENT {qubit_idx+1}/{len(N_QUBITS_LIST)} — {n_qubits} QUBITS")
    print(f"{'='*60}")

    seed_results = {m: {"accuracy": [], "f1": [], "precision": [], "recall": []}
                    for m in MODELS}

    for s_idx, seed in enumerate(SEEDS):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        print(f"\n  ── Seed {seed}  ({s_idx+1}/{len(SEEDS)}) ──────────────────────")

        # 1. Supervised VQC
        print(f"\n  > [1/6] Supervised VQC Training")
        vqc_model = train_supervised_vqc(X_vqc_train, y_train,
                                         n_qubits, seed=seed)

        # 2. Extract VQC features
        print(f"\n  > [2/6] VQC Feature Extraction")
        Q_train   = extract_vqc_features(vqc_model, X_vqc_train, "train")
        Q_test    = extract_vqc_features(vqc_model, X_vqc_test,  "test ")

        # Hybrid features
        X_hyb_train = np.hstack([X_cls_train, Q_train])
        X_hyb_test  = np.hstack([X_cls_test,  Q_test])
        print(f"    Hybrid: {X_cls_train.shape[1]}d + {Q_train.shape[1]}d "
              f"= {X_hyb_train.shape[1]}d")

        # 3. Classical LGB
        print("\n  > [3/6] Classical LGB")
        clf_lgb = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed)
        clf_lgb.fit(X_cls_train, y_train)
        r = full_metrics(y_test, clf_lgb.predict(X_cls_test),
                         f"Classical LGB (s={seed})")
        for k in ["accuracy","f1","precision","recall"]:
            seed_results["CLASSICAL_LGB"][k].append(r[k])

        # 4. Classical DL
        print("\n  > [4/6] Classical DL")
        dl_cls = train_dl(X_cls_train, y_train, seed=seed, label=f"Cls s{seed}")
        r = full_metrics(y_test, predict_dl(dl_cls, X_cls_test),
                         f"Classical DL (s={seed})")
        for k in ["accuracy","f1","precision","recall"]:
            seed_results["CLASSICAL_DL"][k].append(r[k])

        # 5. Ensemble classical (soft vote LGB + DL)
        p_lgb     = clf_lgb.predict_proba(X_cls_test)
        p_dl      = proba_dl(dl_cls, X_cls_test)
        ens_pred  = np.argmax(0.6 * p_lgb + 0.4 * p_dl, axis=1)
        r = full_metrics(y_test, ens_pred,
                         f"Ensemble Classical (s={seed})")
        for k in ["accuracy","f1","precision","recall"]:
            seed_results["ENSEMBLE_CLASSICAL"][k].append(r[k])

        # 6. Hybrid LGB
        print("\n  > [5/6] Hybrid LGB + DL")
        hyb_lgb = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed)
        hyb_lgb.fit(X_hyb_train, y_train)
        r = full_metrics(y_test, hyb_lgb.predict(X_hyb_test),
                         f"Hybrid LGB VQC-{n_qubits}q (s={seed})")
        for k in ["accuracy","f1","precision","recall"]:
            seed_results["HYB_LGB"][k].append(r[k])

        # 7. Hybrid DL
        hyb_dl = train_dl(X_hyb_train, y_train, seed=seed,
                          label=f"Hyb {n_qubits}q s{seed}")
        r = full_metrics(y_test, predict_dl(hyb_dl, X_hyb_test),
                         f"Hybrid DL VQC-{n_qubits}q (s={seed})")
        for k in ["accuracy","f1","precision","recall"]:
            seed_results["HYB_DL"][k].append(r[k])

        # 8. Ensemble hybrid (soft vote)
        p_hlgb    = hyb_lgb.predict_proba(X_hyb_test)
        p_hdl     = proba_dl(hyb_dl, X_hyb_test)
        p_vqc     = vqc_proba(vqc_model, X_vqc_test)
        ens_h     = np.argmax(0.5 * p_hlgb + 0.3 * p_hdl + 0.2 * p_vqc, axis=1)
        r = full_metrics(y_test, ens_h,
                         f"Ensemble Hybrid VQC-{n_qubits}q (s={seed})")
        for k in ["accuracy","f1","precision","recall"]:
            seed_results["ENSEMBLE_HYBRID"][k].append(r[k])

    # Summary
    elapsed = time.time() - run_start
    print(f"\n{'='*60}")
    print(f"  SUMMARY — {n_qubits} QUBITS | {elapsed/60:.1f} min")
    print(f"{'='*60}")
    print(f"\n  {'Model':<26}  {'Accuracy':>18}  {'F1 Score':>18}")
    print(f"  {'-'*66}")
    for model_name, metrics in seed_results.items():
        accs = metrics["accuracy"]; f1s = metrics["f1"]
        marker = " <-- BEST" if np.mean(accs) == max(
            np.mean(v["accuracy"]) for v in seed_results.values()) else ""
        print(f"  {model_name:<26}  "
              f"{np.mean(accs):.4f} +/- {np.std(accs):.4f}    "
              f"{np.mean(f1s):.4f} +/- {np.std(f1s):.4f}{marker}")
        all_results.append({
            "n_qubits":       n_qubits,
            "model":          model_name,
            "acc_mean":       np.mean(accs),
            "acc_std":        np.std(accs),
            "f1_mean":        np.mean(f1s),
            "f1_std":         np.std(f1s),
            "precision_mean": np.mean(metrics["precision"]),
            "recall_mean":    np.mean(metrics["recall"]),
        })

    remaining = len(N_QUBITS_LIST) - qubit_idx - 1
    if remaining > 0:
        print(f"\n  ETA: ~{elapsed/60*remaining:.0f} min ({remaining} left)")

# =============================================================================
# STEP 5 — SAVE + PLOT
# =============================================================================
print("\n\n[5/5] Saving...")
results_df = pd.DataFrame(all_results)
csv_path   = os.path.join(RESULTS_DIR, "mrpc_final_results.csv")
results_df.to_csv(csv_path, index=False)

print("\n" + "="*60)
print("  FINAL RESULTS TABLE")
print("="*60)
print(results_df[["n_qubits","model","acc_mean","acc_std",
                   "f1_mean","f1_std"]].to_string(index=False))

# Plot — show all 6 model types, focus on hybrid vs classical
plot_models  = ["CLASSICAL_LGB","CLASSICAL_DL","ENSEMBLE_CLASSICAL",
                "HYB_LGB","HYB_DL","ENSEMBLE_HYBRID"]
plot_labels  = ["Cls LGB","Cls DL","Ens Classical",
                "Hyb LGB","Hyb DL","Ens Hybrid"]
colors       = ["steelblue","coral","navy",
                "mediumseagreen","darkorchid","darkgreen"]
width        = 0.13
x            = np.arange(len(N_QUBITS_LIST))

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for metric_key, ax, title in zip(
    ["acc","f1"], axes, ["Accuracy","Weighted F1"]
):
    for i, (m, lab, col) in enumerate(zip(plot_models, plot_labels, colors)):
        sub  = results_df[results_df.model == m]
        vals = [sub[sub.n_qubits==q][f"{metric_key}_mean"].values[0] for q in N_QUBITS_LIST]
        stds = [sub[sub.n_qubits==q][f"{metric_key}_std"].values[0]  for q in N_QUBITS_LIST]
        ax.bar(x + i*width, vals, width, label=lab, color=col,
               yerr=stds, capsize=3, alpha=0.87)
    ax.set_xticks(x + 2.5*width)
    ax.set_xticklabels([f"{q}q" for q in N_QUBITS_LIST], fontsize=12)
    ax.set_ylabel(title, fontsize=12)
    ax.set_ylim(0.60, 1.00)
    ax.set_title(
        f"Q Foresight — MRPC | {title}\n"
        f"all-mpnet-base-v2 | Seeds: {SEEDS} | Supervised VQC",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
chart_path = os.path.join(RESULTS_DIR, "mrpc_final_chart.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")

print(f"\n  CSV   : {csv_path}")
print(f"  Chart : {chart_path}")
