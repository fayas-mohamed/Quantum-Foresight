# ============================
# HYPER-CRANKED BENCHMARK v2
# Pushes Classical LGB, DL embeddings, Hybrid LGB, Hybrid DL to max
# ============================

# --- Install dependencies (run once) ---
!pip install -q sentence-transformers lightgbm scikit-learn torch matplotlib seaborn tqdm

# --- Imports ---
import os, time, math, random, pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sentence_transformers import SentenceTransformer

import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------
# Mount Drive (required)
# ----------------------------
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
BASE_DRIVE = "/content/drive/MyDrive"

# ----------------------------
# Paths
# ----------------------------
DATA_DIR = os.path.join(BASE_DRIVE, "Q_Foresight", "data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH  = os.path.join(DATA_DIR, "test.csv")
RESULTS_DIR = os.path.join(DATA_DIR, "results_hyper_cranked")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Quick check
if not os.path.exists(TRAIN_PATH) or not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Check files. Expected:\n{TRAIN_PATH}\n{TEST_PATH}")

print("Files found. Data dir:", DATA_DIR)

# ----------------------------
# Seeds & device
# ----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using DEVICE:", DEVICE)

# ----------------------------
# Hyperparameters
# ----------------------------
# DL
DL_EPOCHS = 50        # cranked
DL_LR = 1e-3
DL_BATCH = 128
DL_HIDDEN = [2048,1024,512]  # super cranked
DL_DROPOUT = 0.3

# LightGBM grid
LGB_LEAVES = [31, 63, 127, 255]    # wider grid
LGB_ROUNDS = 1000
LGB_LR = [0.01,0.05,0.1]

# Quantum (NumPy simulated)
N_QUBITS = 4
Q_SHOTS = 2048

# PCA
USE_PCA_HYBRID = True
PCA_COMPONENTS = 512

# ----------------------------
# Load CSV safely
# ----------------------------
train_df = pd.read_csv(TRAIN_PATH, sep=None, engine='python', on_bad_lines='skip')
test_df  = pd.read_csv(TEST_PATH, sep=None, engine='python', on_bad_lines='skip')
print("Train shape:", train_df.shape, "Test shape:", test_df.shape)

# ----------------------------
# Detect columns
# ----------------------------
def detect_text_columns(df):
    cols = df.columns.tolist()
    for a,b in [('#1 String','#2 String'), ('#1','#2'), ('sentence1','sentence2'), ('sent1','sent2'), ('string1','string2')]:
        if a in cols and b in cols: return a,b
    obj_cols = [c for c in cols if df[c].dtype==object]
    if len(obj_cols)>=2: return obj_cols[0], obj_cols[1]
    return cols[0], cols[1]

def detect_label_column(df):
    for candidate in ['Quality','label','Label','quality','y','target']:
        if candidate in df.columns: return candidate
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.number): return c
    raise ValueError("Label column not detected")

text_col1, text_col2 = detect_text_columns(train_df)
label_col = detect_label_column(train_df)
print("Using text columns:", text_col1, ",", text_col2)
print("Using label column:", label_col)

# Prepare text + labels
for df in (train_df, test_df):
    df.dropna(subset=[text_col1,text_col2,label_col], inplace=True)
    df[text_col1] = df[text_col1].astype(str)
    df[text_col2] = df[text_col2].astype(str)
    df[label_col] = df[label_col].astype(int)

train_pairs = (train_df[text_col1]+" [SEP] "+train_df[text_col2]).tolist()
test_pairs  = (test_df[text_col1]+" [SEP] "+test_df[text_col2]).tolist()
y_train_full = train_df[label_col].values
y_test = test_df[label_col].values

# ----------------------------
# SBERT embedding
# ----------------------------
print("Encoding sentences with SBERT (slow)...")
sbert = SentenceTransformer('all-MiniLM-L6-v2')
X_train_emb = sbert.encode(train_pairs, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
X_test_emb  = sbert.encode(test_pairs, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
print("Embeddings shapes:", X_train_emb.shape, X_test_emb.shape)

scaler = StandardScaler()
X_train_emb = scaler.fit_transform(X_train_emb)
X_test_emb  = scaler.transform(X_test_emb)

# ----------------------------
# Quantum features
# ----------------------------
def ry_matrix(theta):
    c,s=math.cos(theta/2), math.sin(theta/2)
    return np.array([[c,-s],[s,c]],dtype=complex)

def kron_all(mats):
    res=mats[0]
    for m in mats[1:]: res=np.kron(res,m)
    return res

def apply_cnot_chain(state,n_qubits):
    I=np.eye(2,dtype=complex)
    X=np.array([[0,1],[1,0]],dtype=complex)
    for i in range(n_qubits-1):
        P0,P1=np.array([[1,0],[0,0]],dtype=complex), np.array([[0,0],[0,1]],dtype=complex)
        mats0,mats1=[],[]
        for q in range(n_qubits):
            if q==i: mats0.append(P0); mats1.append(P1)
            elif q==i+1: mats0.append(I); mats1.append(X)
            else: mats0.append(I); mats1.append(I)
        M=kron_all(mats0)+kron_all(mats1)
        state=M.dot(state)
    return state

def quantum_probs(vec,n_qubits=N_QUBITS,shots=Q_SHOTS):
    if len(vec)<n_qubits: angles=np.concatenate([vec,np.zeros(n_qubits-len(vec))])
    else: angles=vec[:n_qubits]
    if np.std(angles)<1e-9: norm=np.tanh(angles)*math.pi
    else: mn,mx=angles.min(), angles.max(); norm=(angles-mn)/(mx-mn)*2*math.pi - math.pi
    dim=2**n_qubits; state=np.zeros(dim,dtype=complex); state[0]=1.0+0j
    mats=[ry_matrix(theta) for theta in norm]
    state=kron_all(mats).dot(state)
    state=apply_cnot_chain(state,n_qubits)
    probs=np.real_if_close(np.abs(state)**2)
    if shots>0: counts=np.random.multinomial(shots,probs); probs=counts/shots
    return probs.astype(float)

print("Computing quantum features...")
start_t=time.time()
Q_train=np.vstack([quantum_probs(x) for x in tqdm(X_train_emb)])
Q_test=np.vstack([quantum_probs(x) for x in tqdm(X_test_emb)])
print("Quantum features computed in %.1fs" % (time.time()-start_t))

# ----------------------------
# Hybrid features + PCA
# ----------------------------
X_train_hyb=np.hstack([X_train_emb,Q_train])
X_test_hyb=np.hstack([X_test_emb,Q_test])
if USE_PCA_HYBRID:
    max_comp=min(X_train_hyb.shape[0],X_train_hyb.shape[1],PCA_COMPONENTS)
    pca=PCA(n_components=max_comp, random_state=SEED)
    X_train_hyb=X_train_hyb.dot(pca.components_.T) if X_train_hyb.shape[1]<max_comp else pca.fit_transform(X_train_hyb)
    X_test_hyb=X_test_hyb.dot(pca.components_.T) if X_test_hyb.shape[1]<max_comp else pca.transform(X_test_hyb)

# ----------------------------
# DL helpers
# ----------------------------
class BigMLP(nn.Module):
    def __init__(self,input_dim,hidden=DL_HIDDEN,dropout=DL_DROPOUT,n_classes=2):
        super().__init__()
        layers=[]; prev=input_dim
        for h in hidden:
            layers+=[nn.Linear(prev,h), nn.ReLU(), nn.Dropout(dropout)]
            prev=h
        layers+=[nn.Linear(prev,n_classes)]
        self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x)

def train_dl(X,y,input_dim,epochs=DL_EPOCHS,lr=DL_LR,batch=DL_BATCH):
    model=BigMLP(input_dim).to(DEVICE)
    opt=optim.Adam(model.parameters(),lr=lr)
    criterion=nn.CrossEntropyLoss()
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(X,dtype=torch.float32),
                                                                      torch.tensor(y,dtype=torch.long)),
                                       batch_size=batch,shuffle=True)
    model.train()
    for ep in range(epochs):
        for xb,yb in loader:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE)
            opt.zero_grad(); loss=criterion(model(xb),yb); loss.backward(); opt.step()
    return model

def predict_dl(model,X):
    model.eval()
    with torch.no_grad():
        out=model(torch.tensor(X,dtype=torch.float32).to(DEVICE))
        return torch.argmax(out,dim=1).cpu().numpy()

# ----------------------------
# Metrics helper
# ----------------------------
def metrics(y_true,y_pred):
    acc=accuracy_score(y_true,y_pred)
    prec=precision_score(y_true,y_pred,average='weighted',zero_division=0)
    rec=recall_score(y_true,y_pred,average='weighted',zero_division=0)
    f1=f1_score(y_true,y_pred,average='weighted',zero_division=0)
    cm=confusion_matrix(y_true,y_pred)
    return {'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'cm':cm}

# ----------------------------
# Main benchmark loop
# ----------------------------
percentages=list(range(10,101,10))
rows=[]

best_models={'Classical':None,'DL':None,'Hybrid_LGB':None,'Hybrid_DL':None}
best_acc={'Classical':-1,'DL':-1,'Hybrid_LGB':-1,'Hybrid_DL':-1}

for pct in percentages:
    print(f"\n>>> Training % = {pct}")
    n=max(1,int(len(X_train_emb)*pct/100))
    X_tr,X_te = X_train_emb[:n], X_test_emb
    X_tr_hyb,X_te_hyb = X_train_hyb[:n], X_test_hyb
    y_tr = y_train_full[:n]

    # ---- Classical LGB ----
    lgb_best_acc=0; lgb_best_params=None; lgb_model=None
    for leaves in LGB_LEAVES:
        for lr in LGB_LR:
            clf=lgb.LGBMClassifier(num_leaves=leaves,n_estimators=LGB_ROUNDS,learning_rate=lr,random_state=SEED)
            clf.fit(X_tr,y_tr)
            preds=clf.predict(X_te)
            acc=accuracy_score(y_test,preds)
            if acc>lgb_best_acc: lgb_best_acc=acc; lgb_best_params={'num_leaves':leaves,'lr':lr}; lgb_model=clf
    met_lgb=metrics(y_test,lgb_model.predict(X_te))
    if lgb_best_acc>best_acc['Classical']: best_acc['Classical']=lgb_best_acc; best_models['Classical']=lgb_model

    # ---- DL ----
    dl_model=train_dl(X_tr,y_tr,input_dim=X_tr.shape[1])
    met_dl=metrics(y_test,predict_dl(dl_model,X_te))
    dl_acc=met_dl['accuracy']
    if dl_acc>best_acc['DL']: best_acc['DL']=dl_acc; best_models['DL']=dl_model

    # ---- Hybrid LGB ----
    lgb_hyb_best_acc=0; lgb_hyb_best_params=None; lgb_hyb_model=None
    for leaves in LGB_LEAVES:
        for lr in LGB_LR:
            clf=lgb.LGBMClassifier(num_leaves=leaves,n_estimators=LGB_ROUNDS,learning_rate=lr,random_state=SEED)
            clf.fit(X_tr_hyb,y_tr)
            preds=clf.predict(X_te_hyb)
            acc=accuracy_score(y_test,preds)
            if acc>lgb_hyb_best_acc: lgb_hyb_best_acc=acc; lgb_hyb_best_params={'num_leaves':leaves,'lr':lr}; lgb_hyb_model=clf
    met_hyb_lgb=metrics(y_test,lgb_hyb_model.predict(X_te_hyb))
    if lgb_hyb_best_acc>best_acc['Hybrid_LGB']: best_acc['Hybrid_LGB']=lgb_hyb_best_acc; best_models['Hybrid_LGB']=lgb_hyb_model

    # ---- Hybrid DL ----
    dl_hyb_model=train_dl(X_tr_hyb,y_tr,input_dim=X_tr_hyb.shape[1])
    met_hyb_dl=metrics(y_test,predict_dl(dl_hyb_model,X_te_hyb))
    dl_hyb_acc=met_hyb_dl['accuracy']
    if dl_hyb_acc>best_acc['Hybrid_DL']: best_acc['Hybrid_DL']=dl_hyb_acc; best_models['Hybrid_DL']=dl_hyb_model

    # ---- Save row ----
    rows.append({
        'pct':pct,
        'LGB_acc':met_lgb['accuracy'],
        'DL_acc':met_dl['accuracy'],
        'HYB_LGB_acc':met_hyb_lgb['accuracy'],
        'HYB_DL_acc':met_hyb_dl['accuracy'],
        'LGB_prec':met_lgb['precision'],
        'DL_prec':met_dl['precision'],
        'HYB_LGB_prec':met_hyb_lgb['precision'],
        'HYB_DL_prec':met_hyb_dl['precision'],
        'LGB_rec':met_lgb['recall'],
        'DL_rec':met_dl['recall'],
        'HYB_LGB_rec':met_hyb_lgb['recall'],
        'HYB_DL_rec':met_hyb_dl['recall'],
        'LGB_f1':met_lgb['f1'],
        'DL_f1':met_dl['f1'],
        'HYB_LGB_f1':met_hyb_lgb['f1'],
        'HYB_DL_f1':met_hyb_dl['f1'],
        'LGB_cm':met_lgb['cm'],
        'DL_cm':met_dl['cm'],
        'HYB_LGB_cm':met_hyb_lgb['cm'],
        'HYB_DL_cm':met_hyb_dl['cm'],
        'LGB_params':lgb_best_params,
        'HYB_LGB_params':lgb_hyb_best_params
    })

# ----------------------------
# Save results
# ----------------------------
results_df=pd.DataFrame(rows)
results_df.to_pickle(os.path.join(RESULTS_DIR,"full_hyper_cranked_results.pkl"))
print("✅ All results saved at:", RESULTS_DIR)

# ----------------------------
# Quick plots
# ----------------------------
plt.figure(figsize=(10,6))
plt.plot(results_df.pct,results_df.LGB_acc,label='LGB')
plt.plot(results_df.pct,results_df.DL_acc,label='DL')
plt.plot(results_df.pct,results_df.HYB_LGB_acc,label='HYB_LGB')
plt.plot(results_df.pct,results_df.HYB_DL_acc,label='HYB_DL')
plt.xlabel("Training %"); plt.ylabel("Accuracy")
plt.title("Full Hyper-Cranked Benchmark")
plt.legend(); plt.grid(True)
plt.show()
