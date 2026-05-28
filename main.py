import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, silhouette_score, davies_bouldin_score)
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. CARREGAR DADOS CRUS (cmc.data)
# ============================================================
colunas = [
    'idade_esposa', 'educacao_esposa', 'educacao_marido',
    'num_filhos', 'religiao', 'trabalhando',
    'ocupacao_marido', 'nivel_vida', 'exposicao_midia',
    'metodo_contraceptivo'
]

df = pd.read_csv('data/cmc.data',
                 names=colunas, header=None)

print('DADOS CRUS (cmc.data)')
print(f'Shape: {df.shape}')
print(f'\nPrimeiras 5 linhas:\n{df.head()}')
print(f'\nTipos:\n{df.dtypes}')
print(f'\nValores faltantes:\n{df.isnull().sum()}')

cat_cols = ['educacao_esposa', 'educacao_marido', 'religiao',
            'trabalhando', 'ocupacao_marido', 'nivel_vida', 'exposicao_midia']
num_cols = ['idade_esposa', 'num_filhos']
target = 'metodo_contraceptivo'

# One-hot encoding das categoricas
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)

# Feature columns (todas menos target)
feature_cols = [c for c in df_encoded.columns if c != target]
X = df_encoded[feature_cols].values
y = df[target].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# ============================================================
# 2. SUPERVISIONADO - KNN
# ============================================================
print('\n' + '='*60)
print('KNN - K NEAREST NEIGHBORS')
print('='*60)

# Escalar apenas colunas numericas (primeiras 2: idade_esposa, num_filhos)
num_idx = [0, 1]
scaler_knn = StandardScaler()
X_train_knn = X_train.copy()
X_train_knn[:, num_idx] = scaler_knn.fit_transform(X_train[:, num_idx])
X_test_knn = X_test.copy()
X_test_knn[:, num_idx] = scaler_knn.transform(X_test[:, num_idx])

knn_params = {
    'n_neighbors': [3, 5, 7, 9, 11, 15, 21, 31, 41],
    'weights': ['uniform', 'distance'],
    'metric': ['minkowski'],
    'p': [1, 2],
    'algorithm': ['auto', 'kd_tree'],
    'leaf_size': [20, 30, 50]
}
knn_grid = GridSearchCV(KNeighborsClassifier(), knn_params,
                        cv=5, scoring='accuracy', n_jobs=-1)
knn_grid.fit(X_train_knn, y_train)
knn_best = knn_grid.best_estimator_

knn_pred = knn_best.predict(X_test_knn)
knn_acc = accuracy_score(y_test, knn_pred)
knn_prec = precision_score(y_test, knn_pred, average='weighted')
knn_rec = recall_score(y_test, knn_pred, average='weighted')
knn_f1 = f1_score(y_test, knn_pred, average='weighted')

print(f'Melhores hiperparametros: {knn_grid.best_params_}')
print(f'Acurácia: {knn_acc:.4f}')
print(f'Precisão (weighted): {knn_prec:.4f}')
print(f'Recall (weighted): {knn_rec:.4f}')
print(f'F1-score (weighted): {knn_f1:.4f}')
print(f'\nClassification Report:\n{classification_report(y_test, knn_pred)}')

# ============================================================
# 3. SUPERVISIONADO - ARVORE DE DECISAO
# ============================================================
print('='*60)
print('ARVORE DE DECISAO')
print('='*60)

dt_params = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [3, 5, 7, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10, 20, 30],
    'min_samples_leaf': [1, 2, 4, 8, 12],
    'max_features': [None, 'sqrt', 'log2'],
    'class_weight': [None, 'balanced'],
    'splitter': ['best', 'random'],
    'ccp_alpha': [0.0, 0.001, 0.01]
}
dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42),
                       dt_params, cv=5, scoring='accuracy', n_jobs=-1)
dt_grid.fit(X_train, y_train)
dt_best = dt_grid.best_estimator_

dt_pred = dt_best.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)
dt_prec = precision_score(y_test, dt_pred, average='weighted')
dt_rec = recall_score(y_test, dt_pred, average='weighted')
dt_f1 = f1_score(y_test, dt_pred, average='weighted')

print(f'Melhores hiperparametros: {dt_grid.best_params_}')
print(f'Acurácia: {dt_acc:.4f}')
print(f'Precisão (weighted): {dt_prec:.4f}')
print(f'Recall (weighted): {dt_rec:.4f}')
print(f'F1-score (weighted): {dt_f1:.4f}')
print(f'\nClassification Report:\n{classification_report(y_test, dt_pred)}')

# ============================================================
# 4. SUPERVISIONADO - REDE NEURAL ARTIFICIAL (MLP)
# ============================================================
print('='*60)
print('REDE NEURAL ARTIFICIAL - MLP')
print('='*60)

scaler_nn = StandardScaler()
X_train_nn = scaler_nn.fit_transform(X_train)
X_test_nn = scaler_nn.transform(X_test)

mlp_params = {
    'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50),
                           (100, 50, 25), (150, 100, 50)],
    'activation': ['relu', 'tanh'],
    'solver': ['adam', 'sgd'],
    'alpha': [0.0001, 0.001, 0.01],
    'learning_rate': ['constant', 'adaptive'],
    'learning_rate_init': [0.001, 0.01],
    'max_iter': [500]
}
mlp_grid = GridSearchCV(MLPClassifier(random_state=42, early_stopping=True),
                        mlp_params, cv=3, scoring='accuracy', n_jobs=-1)
mlp_grid.fit(X_train_nn, y_train)
mlp_best = mlp_grid.best_estimator_

mlp_pred = mlp_best.predict(X_test_nn)
mlp_acc = accuracy_score(y_test, mlp_pred)
mlp_prec = precision_score(y_test, mlp_pred, average='weighted')
mlp_rec = recall_score(y_test, mlp_pred, average='weighted')
mlp_f1 = f1_score(y_test, mlp_pred, average='weighted')

print(f'Melhores hiperparametros: {mlp_grid.best_params_}')
print(f'Acurácia: {mlp_acc:.4f}')
print(f'Precisão (weighted): {mlp_prec:.4f}')
print(f'Recall (weighted): {mlp_rec:.4f}')
print(f'F1-score (weighted): {mlp_f1:.4f}')
print(f'\nClassification Report:\n{classification_report(y_test, mlp_pred)}')

# ============================================================
# 5. NAO SUPERVISIONADO - K-MEANS
# ============================================================
print('='*60)
print('K-MEANS (NAO SUPERVISIONADO)')
print('='*60)

X_kmeans = StandardScaler().fit_transform(X)

inertias = []
silhouettes = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_kmeans)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_kmeans, labels))

best_k = K_range[np.argmax(silhouettes)]
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
km_labels = km_final.fit_predict(X_kmeans)
km_sil = silhouette_score(X_kmeans, km_labels)
km_db = davies_bouldin_score(X_kmeans, km_labels)

print(f'Melhor K (silhouette): {best_k}')
print(f'Silhouette Score: {km_sil:.4f}')
print(f'Davies-Bouldin Index: {km_db:.4f}')
print(f'\nDistribuicao dos clusters:')
for i in range(best_k):
    print(f'  Cluster {i}: {np.sum(km_labels == i)} amostras')

print(f'\nCruzamento clusters x classes reais:')
cross = pd.crosstab(pd.Series(km_labels, name='Cluster'),
                    pd.Series(y, name='Classe Real'))
print(cross)

# ============================================================
# 6. VISUALIZACOES - COMPARACAO
# ============================================================
print('\n' + '='*60)
print('GERANDO GRAFICOS...')
print('='*60)

modelos = ['KNN', 'Arvore Decisao', 'Rede Neural']
metricas = ['Acurácia', 'Precisão', 'Recall', 'F1-Score']
valores = {
    'Acurácia': [knn_acc, dt_acc, mlp_acc],
    'Precisão': [knn_prec, dt_prec, mlp_prec],
    'Recall': [knn_rec, dt_rec, mlp_rec],
    'F1-Score': [knn_f1, dt_f1, mlp_f1]
}

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Grafico 1: Barras comparativo metricas
ax1 = axes[0, 0]
x = np.arange(len(modelos))
width = 0.2
cores = ['#4ECDC4', '#FF6B6B', '#45B7D1', '#96CEB4']
for i, (met, vals) in enumerate(valores.items()):
    bars = ax1.bar(x + i*width, vals, width, label=met, color=cores[i])
    for bar, v in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{v:.3f}', ha='center', va='bottom', fontsize=9)
ax1.set_xticks(x + width*1.5)
ax1.set_xticklabels(modelos)
ax1.set_ylabel('Score')
ax1.set_title('Comparacao de Metricas por Modelo')
ax1.legend(loc='lower right')
ax1.set_ylim(0, 1.1)

# Grafico 2: Heatmap
ax2 = axes[0, 1]
ax2.axis('off')
tabela = np.array([[knn_acc, knn_prec, knn_rec, knn_f1],
                   [dt_acc, dt_prec, dt_rec, dt_f1],
                   [mlp_acc, mlp_prec, mlp_rec, mlp_f1]])
im = ax2.imshow(tabela, cmap='Blues', aspect='auto')
ax2.set_xticks(range(4))
ax2.set_yticks(range(3))
ax2.set_xticklabels(metricas)
ax2.set_yticklabels(modelos)
ax2.set_title('Heatmap - Metricas')
for i in range(3):
    for j in range(4):
        ax2.text(j, i, f'{tabela[i, j]:.3f}', ha='center', va='center',
                 fontsize=11, fontweight='bold',
                 color='white' if tabela[i, j] > 0.4 else 'black')
plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

# Grafico 3: Curva do cotovelo
ax3 = axes[0, 2]
ax3.plot(K_range, inertias, 'bo-', linewidth=2, markersize=6)
ax3.set_xlabel('Numero de Clusters (K)')
ax3.set_ylabel('Inercia')
ax3.set_title('Metodo do Cotovelo - K-Means')
ax3.grid(True, alpha=0.3)
ax3.axvline(x=best_k, color='r', linestyle='--', alpha=0.7,
            label=f'Melhor K={best_k}')
ax3.legend()

# Grafico 4: Silhouette Score
ax4 = axes[1, 0]
ax4.plot(K_range, silhouettes, 'go-', linewidth=2, markersize=6)
ax4.set_xlabel('Numero de Clusters (K)')
ax4.set_ylabel('Silhouette Score')
ax4.set_title('Silhouette Score por K')
ax4.grid(True, alpha=0.3)
ax4.axvline(x=best_k, color='r', linestyle='--', alpha=0.7,
            label=f'Melhor K={best_k}')
ax4.legend()

# Grafico 5: Matrizes de confusao
ax5 = axes[1, 1]
ax5.axis('off')
cm_knn = confusion_matrix(y_test, knn_pred)
cm_dt = confusion_matrix(y_test, dt_pred)
cm_mlp = confusion_matrix(y_test, mlp_pred)
classes = ['Nenhum', 'Longo', 'Curto']

fig_cms, axes_cms = plt.subplots(1, 3, figsize=(16, 4))
for ax_cm, cm, nome in zip(axes_cms, [cm_knn, cm_dt, cm_mlp],
                            ['KNN', 'Arvore Decisao', 'Rede Neural']):
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(ax=ax_cm, cmap='Blues', colorbar=False, values_format='d')
    ax_cm.set_title(f'{nome}')
    ax_cm.grid(False)
fig_cms.suptitle('Matrizes de Confusao', fontsize=14, fontweight='bold')
plt.tight_layout()
fig_cms.savefig('output/matrizes_confusao.png',
                dpi=150, bbox_inches='tight')
plt.close(fig_cms)

# Grafico 6: Comparacao final
ax6 = axes[1, 2]
x_met = np.arange(len(metricas))
bars1 = ax6.bar(x_met - width, [knn_acc, knn_prec, knn_rec, knn_f1],
                width, label='KNN', color='#4ECDC4')
bars2 = ax6.bar(x_met, [dt_acc, dt_prec, dt_rec, dt_f1],
                width, label='Arvore', color='#FF6B6B')
bars3 = ax6.bar(x_met + width, [mlp_acc, mlp_prec, mlp_rec, mlp_f1],
                width, label='Rede Neural', color='#45B7D1')
ax6.set_xticks(x_met)
ax6.set_xticklabels(metricas)
ax6.set_ylabel('Score')
ax6.set_title('Comparacao Final')
ax6.legend()
ax6.set_ylim(0, 0.8)
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
fig.savefig('output/comparacao_modelos.png',
            dpi=150, bbox_inches='tight')

# Arvore de decisao
feature_names = list(df_encoded.drop(target, axis=1).columns)
plt.figure(figsize=(20, 10))
plot_tree(dt_best, filled=True, feature_names=feature_names,
          class_names=['Nenhum', 'Longo', 'Curto'],
          rounded=True, fontsize=9)
plt.title('Arvore de Decisao - Estrutura', fontsize=14, fontweight='bold')
plt.savefig('output/arvore_decisao.png',
            dpi=150, bbox_inches='tight')
plt.close()

plt.show()
print('\nGRAFICOS SALVOS EM:')
print('  - output/comparacao_modelos.png')
print('  - output/matrizes_confusao.png')
print('  - output/arvore_decisao.png')

# ============================================================
# 7. RESUMO FINAL
# ============================================================
print('\n' + '='*60)
print('RESUMO FINAL')
print('='*60)
print(f'\n{"Modelo":<20} {"Acurácia":<10} {"Precisão":<10} {"Recall":<10} {"F1":<10}')
print('-'*60)
print(f'{"KNN":<20} {knn_acc:<10.4f} {knn_prec:<10.4f} {knn_rec:<10.4f} {knn_f1:<10.4f}')
print(f'{"Arvore Decisao":<20} {dt_acc:<10.4f} {dt_prec:<10.4f} {dt_rec:<10.4f} {dt_f1:<10.4f}')
print(f'{"Rede Neural":<20} {mlp_acc:<10.4f} {mlp_prec:<10.4f} {mlp_rec:<10.4f} {mlp_f1:<10.4f}')
print('-'*60)

melhor_nome = ['KNN', 'Arvore Decisao', 'Rede Neural'][np.argmax([knn_acc, dt_acc, mlp_acc])]
print(f'\nMelhor modelo: {melhor_nome} (Acurácia: {max(knn_acc, dt_acc, mlp_acc):.4f})')

print(f'\n--- K-MEANS ---')
print(f'Melhor K: {best_k}')
print(f'Silhouette Score: {km_sil:.4f}')
print(f'Davies-Bouldin: {km_db:.4f}')
