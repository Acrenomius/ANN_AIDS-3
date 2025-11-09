# hiv_ann_pipeline.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, auc, classification_report)
from sklearn.utils import resample
import matplotlib.pyplot as plt
import joblib
import os
import sys

# Keras import bilan urinish
use_keras = True
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, models
except Exception as e:
    use_keras = False
    from sklearn.neural_network import MLPClassifier
    print("TensorFlow not available; will use sklearn's MLPClassifier instead.", file=sys.stderr)

# --- 1. Sintetik dataset yaratish (o'zingizdagi haqiqiy dataset bilan almashtiring) ---
np.random.seed(42)
n_samples = 2000
p_positive = 0.10
y = np.random.choice([0,1], size=n_samples, p=[1-p_positive, p_positive])

cd4 = np.where(y==1, np.random.normal(300, 120, size=n_samples), np.random.normal(800, 150, size=n_samples))
cd8 = np.where(y==1, np.random.normal(900, 200, size=n_samples), np.random.normal(700, 180, size=n_samples))
viral_load = np.where(y==1, np.random.lognormal(mean=6.5, sigma=1.0, size=n_samples), np.random.lognormal(mean=2.0, sigma=0.8, size=n_samples))
age = np.random.randint(18, 70, size=n_samples)
sex = np.random.choice([0,1], size=n_samples, p=[0.48, 0.52])
symptoms = np.where(y==1, np.random.poisson(3, size=n_samples), np.random.poisson(1, size=n_samples))
wbc = np.where(y==1, np.random.normal(5.0, 1.2, size=n_samples), np.random.normal(6.5, 1.0, size=n_samples))

df = pd.DataFrame({
    "CD4": cd4,
    "CD8": cd8,
    "ViralLoad": viral_load,
    "Age": age,
    "Sex": sex,
    "Symptoms": symptoms,
    "WBC": wbc,
    "HIV_Positive": y
})

# clipping unrealistic values
df["CD4"] = df["CD4"].clip(10, 2000)
df["CD8"] = df["CD8"].clip(50, 3000)
df["ViralLoad"] = df["ViralLoad"].clip(0.1, 1e7)
df["WBC"] = df["WBC"].clip(0.1, 50)
df["Symptoms"] = df["Symptoms"].clip(0, 20)

# --- 2. Train/Test split (stratified) ---
X = df.drop(columns=["HIV_Positive"])
y = df["HIV_Positive"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

# --- 3. Oversample minority in training set (simple resampling) ---
train = pd.concat([X_train, y_train], axis=1)
minority = train[train["HIV_Positive"]==1]
majority = train[train["HIV_Positive"]==0]
minority_upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=42)
train_balanced = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=42).reset_index(drop=True)

X_train_bal = train_balanced.drop(columns=["HIV_Positive"])
y_train_bal = train_balanced["HIV_Positive"]

# --- 4. Standardize numerical features (fit on training) ---
scaler = StandardScaler()
X_train_bal_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled = scaler.transform(X_test)

# --- 5. Helper eval function ---
def evaluate_model(model, X_test, y_test, name="Model", predict_proba=True):
    if predict_proba and hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:,1]
    else:
        try:
            probs = model.predict(X_test).ravel()
        except:
            probs = model.decision_function(X_test)
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    roc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, zero_division=0)
    metrics = {"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "ROC_AUC": roc}
    return metrics, cm, probs, report

results = []

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_bal_scaled, y_train_bal)
metrics_lr, cm_lr, probs_lr, report_lr = evaluate_model(lr, X_test_scaled, y_test, name="LogisticRegression", predict_proba=True)
results.append(metrics_lr)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_bal, y_train_bal)
metrics_rf, cm_rf, probs_rf, report_rf = evaluate_model(rf, X_test, y_test, name="RandomForest", predict_proba=True)
results.append(metrics_rf)

# MLP (Keras if available)
if use_keras:
    tf.random.set_seed(42)
    input_dim = X_train_bal_scaled.shape[1]
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    es = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    history = model.fit(X_train_bal_scaled, y_train_bal, validation_split=0.1, epochs=100, batch_size=32, callbacks=[es], verbose=1)
    probs_keras = model.predict(X_test_scaled).ravel()
    metrics_keras, cm_keras, probs_keras, report_keras = evaluate_model(model, X_test_scaled, y_test, name="Keras_MLP", predict_proba=False)
    results.append(metrics_keras)
else:
    from sklearn.neural_network import MLPClassifier
    mlp = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300, random_state=42)
    mlp.fit(X_train_bal_scaled, y_train_bal)
    metrics_mlp, cm_mlp, probs_mlp, report_mlp = evaluate_model(mlp, X_test_scaled, y_test, name="Sklearn_MLP", predict_proba=True)
    results.append(metrics_mlp)

# --- 6. Results table ---
results_df = pd.DataFrame(results).set_index("Model")
print("\n=== Model evaluation summary ===")
print(results_df)

# Print reports
print("\n--- Logistic Regression report ---\n", report_lr)
print("Confusion matrix:\n", cm_lr)
print("\n--- Random Forest report ---\n", report_rf)
print("Confusion matrix:\n", cm_rf)
if use_keras:
    print("\n--- Keras MLP report ---\n", report_keras)
    print("Confusion matrix:\n", cm_keras)
else:
    print("\n--- Sklearn MLP report ---\n", report_mlp)
    print("Confusion matrix:\n", cm_mlp)

# --- 7. ROC plot ---
plt.figure()
fpr_lr, tpr_lr, _ = roc_curve(y_test, probs_lr)
plt.plot(fpr_lr, tpr_lr, label=f'Logistic (AUC = {auc(fpr_lr,tpr_lr):.3f})')
fpr_rf, tpr_rf, _ = roc_curve(y_test, probs_rf)
plt.plot(fpr_rf, tpr_rf, label=f'RF (AUC = {auc(fpr_rf,tpr_rf):.3f})')
if use_keras:
    fpr_k, tpr_k, _ = roc_curve(y_test, probs_keras)
    plt.plot(fpr_k, tpr_k, label=f'Keras_MLP (AUC = {auc(fpr_k,tpr_k):.3f})')
else:
    fpr_m, tpr_m, _ = roc_curve(y_test, probs_mlp)
    plt.plot(fpr_m, tpr_m, label=f'Sklearn_MLP (AUC = {auc(fpr_m,tpr_m):.3f})')
plt.plot([0,1],[0,1],'--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Model Comparison')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

# --- 8. Confusion matrices ---
def plot_confusion(cm, title="Confusion Matrix"):
    plt.figure()
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    plt.xticks([0,1])
    plt.yticks([0,1])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i,j], ha="center", va="center")
    plt.show()

plot_confusion(cm_lr, "Logistic Regression")
plot_confusion(cm_rf, "Random Forest")
if use_keras:
    plot_confusion(cm_keras, "Keras MLP")
else:
    plot_confusion(cm_mlp, "Sklearn MLP")

# --- 9. Training history (if Keras) ---
if use_keras:
    plt.figure()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Keras MLP Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(['train','val'])
    plt.show()
    plt.figure()
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Keras MLP Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(['train','val'])
    plt.show()

# --- 10. Feature importance from Random Forest ---
fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nRandom Forest feature importances:\n", fi)

# --- 11. Save models and scaler ---
out_dir = "hiv_models_outputs"
os.makedirs(out_dir, exist_ok=True)
joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
joblib.dump(rf, os.path.join(out_dir, "random_forest.pkl"))
joblib.dump(lr, os.path.join(out_dir, "logistic_regression.pkl"))
if use_keras:
    model.save(os.path.join(out_dir, "keras_mlp.h5"))
else:
    joblib.dump(mlp, os.path.join(out_dir, "sklearn_mlp.pkl"))
results_df.to_csv(os.path.join(out_dir, "model_results_summary.csv"))
print("\nSaved outputs to:", out_dir)