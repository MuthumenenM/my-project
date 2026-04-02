"""
Predictive Modeling Using Machine Learning
Task 2 - Due: 14 Apr 2026
Dataset: Titanic Survival Prediction (classic supervised learning dataset)
Models: Logistic Regression, Decision Tree, Random Forest
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. CREATE DATASET (Titanic-style synthetic)
# ─────────────────────────────────────────────
np.random.seed(42)
n = 800

age      = np.random.randint(1, 80, n)
pclass   = np.random.choice([1, 2, 3], n, p=[0.2, 0.3, 0.5])
sex      = np.random.choice(['male', 'female'], n, p=[0.6, 0.4])
fare     = np.where(pclass==1,
               np.random.uniform(60,500,n),
               np.where(pclass==2,
                   np.random.uniform(15,60,n),
                   np.random.uniform(5,15,n)))
sibsp    = np.random.choice([0,1,2,3], n, p=[0.6,0.2,0.1,0.1])
embarked = np.random.choice(['S','C','Q'], n, p=[0.7,0.2,0.1])

# Survival logic (realistic)
survival_prob = (
    0.4
    + (sex == 'female') * 0.35
    + (pclass == 1) * 0.2
    + (pclass == 2) * 0.05
    - (age > 50) * 0.1
    - (sibsp > 1) * 0.05
    + np.random.normal(0, 0.08, n)
)
survival_prob = np.clip(survival_prob, 0.05, 0.95)
survived = (np.random.rand(n) < survival_prob).astype(int)

df = pd.DataFrame({
    'Age': age, 'Pclass': pclass, 'Sex': sex,
    'Fare': fare, 'SibSp': sibsp,
    'Embarked': embarked, 'Survived': survived
})

print("=" * 60)
print("  PREDICTIVE MODELING USING MACHINE LEARNING")
print("  Titanic Survival Prediction")
print("=" * 60)
print(f"\nDataset Shape: {df.shape}")
print(f"Survival Rate: {df['Survived'].mean()*100:.1f}%")
print("\nFirst 5 rows:")
print(df.head())

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
le = LabelEncoder()
df['Sex_enc']      = le.fit_transform(df['Sex'])
df['Embarked_enc'] = le.fit_transform(df['Embarked'])

features = ['Age','Pclass','Fare','SibSp','Sex_enc','Embarked_enc']
X = df[features]
y = df['Survived']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Testing  set: {X_test.shape[0]} samples")

# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    results[name] = {
        "model": model, "y_pred": y_pred, "y_prob": y_prob,
        "accuracy": acc, "fpr": fpr, "tpr": tpr, "auc": roc_auc,
        "cm": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred)
    }
    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"  Accuracy : {acc*100:.2f}%  |  AUC: {roc_auc:.3f}")
    print(results[name]["report"])

# ─────────────────────────────────────────────
# 4. VISUALIZATIONS  (5-panel dashboard)
# ─────────────────────────────────────────────
COLORS = {
    "Logistic Regression": "#4361EE",
    "Decision Tree":       "#F72585",
    "Random Forest":       "#4CC9F0",
}
BG  = "#0D1117"
PANEL = "#161B22"
TXT = "#E6EDF3"
GRID = "#21262D"

fig = plt.figure(figsize=(20, 16), facecolor=BG)
fig.suptitle("Predictive Modeling — Titanic Survival",
             fontsize=22, fontweight='bold', color=TXT, y=0.98)

gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35,
                      left=0.06, right=0.97, top=0.93, bottom=0.06)

# ── Panel 1: Model Accuracy Comparison ──────
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor(PANEL)
names  = list(results.keys())
accs   = [results[n]["accuracy"]*100 for n in names]
colors = [COLORS[n] for n in names]
bars   = ax1.bar(["LR","DT","RF"], accs, color=colors, width=0.5, zorder=3)
for bar, val in zip(bars, accs):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.5,
             f"{val:.1f}%", ha='center', va='bottom',
             color=TXT, fontsize=11, fontweight='bold')
ax1.set_ylim(0, 100)
ax1.set_ylabel("Accuracy (%)", color=TXT)
ax1.set_title("Model Accuracy", color=TXT, fontsize=13, pad=10)
ax1.tick_params(colors=TXT)
ax1.set_facecolor(PANEL)
for spine in ax1.spines.values(): spine.set_edgecolor(GRID)
ax1.yaxis.grid(True, color=GRID, zorder=0)
ax1.set_axisbelow(True)

# ── Panel 2: ROC Curves ─────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(PANEL)
ax2.plot([0,1],[0,1],'--', color='#444', linewidth=1)
for name in names:
    r = results[name]
    ax2.plot(r["fpr"], r["tpr"], color=COLORS[name], linewidth=2.2,
             label=f"{name[:2].strip()} (AUC={r['auc']:.2f})")
ax2.set_xlabel("False Positive Rate", color=TXT)
ax2.set_ylabel("True Positive Rate", color=TXT)
ax2.set_title("ROC Curves", color=TXT, fontsize=13, pad=10)
ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TXT, fontsize=9)
ax2.tick_params(colors=TXT)
for spine in ax2.spines.values(): spine.set_edgecolor(GRID)
ax2.yaxis.grid(True, color=GRID); ax2.xaxis.grid(True, color=GRID)

# ── Panel 3: AUC Comparison ─────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(PANEL)
aucs = [results[n]["auc"] for n in names]
bars3 = ax3.bar(["LR","DT","RF"], aucs, color=colors, width=0.5, zorder=3)
for bar, val in zip(bars3, aucs):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.005,
             f"{val:.3f}", ha='center', va='bottom',
             color=TXT, fontsize=11, fontweight='bold')
ax3.set_ylim(0, 1.0)
ax3.set_ylabel("AUC Score", color=TXT)
ax3.set_title("AUC Score Comparison", color=TXT, fontsize=13, pad=10)
ax3.tick_params(colors=TXT)
for spine in ax3.spines.values(): spine.set_edgecolor(GRID)
ax3.yaxis.grid(True, color=GRID, zorder=0)
ax3.set_axisbelow(True)

# ── Panels 4-6: Confusion Matrices ──────────
for idx, name in enumerate(names):
    ax = fig.add_subplot(gs[1, idx])
    ax.set_facecolor(PANEL)
    cm = results[name]["cm"]
    cm_norm = cm.astype(float) / cm.sum(axis=1)[:, None]
    cmap = plt.cm.Blues if idx==0 else (plt.cm.RdPu if idx==1 else plt.cm.GnBu)
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap, vmin=0, vmax=1)
    ax.set_title(f"Confusion Matrix\n{name}", color=TXT, fontsize=11, pad=8)
    labels = ["Not Survived","Survived"]
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(labels, color=TXT, fontsize=8)
    ax.set_yticklabels(labels, color=TXT, fontsize=8)
    ax.set_xlabel("Predicted", color=TXT)
    ax.set_ylabel("Actual", color=TXT)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)",
                    ha='center', va='center', fontsize=11, fontweight='bold',
                    color='white' if cm_norm[i,j]>0.5 else TXT)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)

# ── Panel 7: Feature Importance (RF) ────────
ax7 = fig.add_subplot(gs[2, 0:2])
ax7.set_facecolor(PANEL)
rf_model = results["Random Forest"]["model"]
importances = rf_model.feature_importances_
feat_names  = ['Age','Pclass','Fare','SibSp','Sex','Embarked']
sorted_idx  = np.argsort(importances)
feat_colors = ["#4CC9F0","#7B2FBE","#4CC9F0","#7B2FBE","#F72585","#4361EE"]
bars7 = ax7.barh(np.array(feat_names)[sorted_idx],
                 importances[sorted_idx],
                 color=[feat_colors[i] for i in sorted_idx], height=0.55, zorder=3)
for bar, val in zip(bars7, importances[sorted_idx]):
    ax7.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
             f"{val:.3f}", va='center', color=TXT, fontsize=10)
ax7.set_xlabel("Importance Score", color=TXT)
ax7.set_title("Feature Importance — Random Forest", color=TXT, fontsize=13, pad=10)
ax7.tick_params(colors=TXT)
for spine in ax7.spines.values(): spine.set_edgecolor(GRID)
ax7.xaxis.grid(True, color=GRID, zorder=0)
ax7.set_axisbelow(True)

# ── Panel 8: Survival by Sex & Class ────────
ax8 = fig.add_subplot(gs[2, 2])
ax8.set_facecolor(PANEL)
pivot = df.groupby(['Pclass','Sex'])['Survived'].mean().unstack()
x = np.arange(3)
w = 0.35
ax8.bar(x-w/2, pivot['female']*100, w, color='#F72585', label='Female', zorder=3)
ax8.bar(x+w/2, pivot['male']*100,   w, color='#4361EE', label='Male',   zorder=3)
ax8.set_xticks(x)
ax8.set_xticklabels(['Class 1','Class 2','Class 3'], color=TXT)
ax8.set_ylabel("Survival Rate (%)", color=TXT)
ax8.set_title("Survival by Class & Sex", color=TXT, fontsize=13, pad=10)
ax8.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TXT)
ax8.tick_params(colors=TXT)
for spine in ax8.spines.values(): spine.set_edgecolor(GRID)
ax8.yaxis.grid(True, color=GRID, zorder=0)
ax8.set_axisbelow(True)
ax8.set_ylim(0, 105)

plt.savefig("/mnt/user-data/outputs/ml_dashboard.png",
            dpi=150, bbox_inches='tight', facecolor=BG)
print("\n✅ Dashboard saved: ml_dashboard.png")

# ─────────────────────────────────────────────
# 5. SAVE FULL PROJECT CODE
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  SUMMARY")
print("="*60)
best = max(results, key=lambda n: results[n]["accuracy"])
print(f"  Best Model  : {best}")
print(f"  Accuracy    : {results[best]['accuracy']*100:.2f}%")
print(f"  AUC Score   : {results[best]['auc']:.3f}")
print("  Models Used : Logistic Regression, Decision Tree, Random Forest")
print("  Visuals     : Confusion Matrices, ROC Curves, Feature Importance")
print("="*60)
