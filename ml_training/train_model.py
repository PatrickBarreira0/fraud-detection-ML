import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score, confusion_matrix
)
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

print("--- 1. CARREGAMENTO E ANÁLISE INICIAL ---")
df = pd.read_csv('../data/creditcard.csv')

df = df.sort_values('Time')

df = df.iloc[:150000]

fraudes = df['Class'].sum()
total = len(df)
print(f"Total de transações: {total}")
print(f"Fraudes: {fraudes} ({fraudes/total*100:.3f}% do total)")
print("-" * 40)

print("\n--- 2. DIVISÃO TEMPORAL (TIME-BASED SPLIT) ---")

split_index = int(len(df) * 0.8) # 80% mais antigas

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

X_train = train_df.drop(['Class', 'Time'], axis=1)
y_train = train_df['Class']

X_test = test_df.drop(['Class', 'Time'], axis=1)
y_test = test_df['Class']

print(f"Treino: {len(X_train)} linhas | Teste: {len(X_test)} linhas")

print("\n--- 3. TREINAMENTO DE MODELOS E TRATAMENTO DE DESBALANCEAMENTO ---")
print("Treinando Baseline Linear (Logistic Regression)...")

log_reg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)

print("Treinando Modelo Baseado em Árvore (Random Forest)...")
rf_model = RandomForestClassifier(
    n_estimators=100, 
    class_weight="balanced", 
    random_state=42, 
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

print("\n--- 4. AVALIAÇÃO COM PROBABILIDADES E THRESHOLD ---")

probs_log_reg = log_reg.predict_proba(X_test)[:, 1] # Probability of being fraud
probs_rf = rf_model.predict_proba(X_test)[:, 1]

THRESHOLD = 0.3
y_pred_rf_custom = (probs_rf >= THRESHOLD).astype(int)

def print_business_metrics(y_true, y_probs, y_pred, model_name):
    print(f"\n>> Resultados: {model_name} (Threshold: {THRESHOLD if 'Custom' in model_name else '0.5'})")
    
    pr_auc = average_precision_score(y_true, y_probs)
    roc_auc = roc_auc_score(y_true, y_probs)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"PR-AUC (Area under PR Curve) : {pr_auc:.4f}")
    print(f"ROC-AUC                      : {roc_auc:.4f}")
    print(f"Precision (Das apontadas, quantas eram fraude?) : {precision:.4f}")
    print(f"Recall    (De TODAS as fraudes, quantas pegamos?) : {recall:.4f}")
    print(f"F1-Score                     : {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    print("\n[ Matriz de Confusão / Impacto de Negócio ]")
    print(f"Verdadeiros Negativos (Clientes normais em paz)  : {cm[0][0]}")
    print(f"Falsos Positivos      (Clientes normais bloqueados) : {cm[0][1]}")
    print(f"Falsos Negativos      (Fraudes que passaram!)       : {cm[1][0]}")
    print(f"Verdadeiros Positivos (Fraudes bloqueadas com sucesso) : {cm[1][1]}")

# Vamos comparar a Regressão (padrão 0.5) com nosso RF (Threshold Customizado)
print_business_metrics(y_test, probs_log_reg, log_reg.predict(X_test), "Logistic Regression (Baseline)")
print_business_metrics(y_test, probs_rf, y_pred_rf_custom, "Random Forest (Custom Threshold)")

print("\n--- 5. EXPORTAÇÃO DO MODELO VENCEDOR ---")

model_path = '../models/modelo_rf.pkl'
joblib.dump(rf_model, model_path)
print(f"Modelo Random Forest salvo em: {model_path} para ser consumido pelo RabbitMQ Worker.")