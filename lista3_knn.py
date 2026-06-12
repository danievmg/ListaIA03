# Lista 3 - KNN (K-Nearest Neighbors)
# Disciplina: Machine Learning
# Aluno: [Seu Nome]

# importando as bibliotecas
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# carregando o dataset
df = pd.read_csv('dataset_emprestimo_aprovacao.csv')

# visualizando os dados iniciais
print("Primeiras linhas:")
print(df.head())
print()

print("Informacoes:")
df.info()
print()

print("Estatisticas basicas:")
print(df.describe())
print()

print("Distribuicao da variavel alvo:")
print(df['emprestimo_aprovado'].value_counts())
print()

# histogramas pra ver a distribuicao de cada variavel
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

df['renda_mensal'].hist(bins=20, ax=axes[0], color='teal', edgecolor='white')
axes[0].set_title('Renda Mensal')

df['score_credito'].hist(bins=20, ax=axes[1], color='teal', edgecolor='white')
axes[1].set_title('Score de Credito')

df['dividas_ativas'].hist(bins=20, ax=axes[2], color='teal', edgecolor='white')
axes[2].set_title('Dividas Ativas')

plt.tight_layout()
plt.savefig('distribuicoes_knn.png')
plt.show()

# separando as variaveis
X = df[['renda_mensal', 'score_credito', 'dividas_ativas']]
y = df['emprestimo_aprovado']

# dividindo em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Treino: {len(X_train)} amostras")
print(f"Teste: {len(X_test)} amostras")
print()

# normalizando os dados
# o KNN usa distancia entre os pontos, entao é importante normalizar
# senão variaveis com valores maiores vao dominar o calculo
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Dados normalizados com sucesso!")
print()

# testando varios valores de K pra ver qual tem melhor desempenho
lista_acuracia = []

for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    acuracia = knn.score(X_test_scaled, y_test)
    lista_acuracia.append(acuracia)

melhor_k = lista_acuracia.index(max(lista_acuracia)) + 1
print(f"Melhor valor de K: {melhor_k}")
print(f"Melhor acuracia: {max(lista_acuracia):.4f}")
print()

# grafico da acuracia por K
plt.figure(figsize=(9, 4))
plt.plot(range(1, 21), lista_acuracia, marker='o', color='teal', linewidth=2)
plt.axvline(x=melhor_k, color='red', linestyle='--', label=f'Melhor K = {melhor_k}')
plt.title('Acuracia por valor de K')
plt.xlabel('K (numero de vizinhos)')
plt.ylabel('Acuracia')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('escolha_k.png')
plt.show()

# treinando o modelo com o melhor K
modelo_knn = KNeighborsClassifier(n_neighbors=melhor_k)
modelo_knn.fit(X_train_scaled, y_train)

# fazendo as previsoes
y_pred = modelo_knn.predict(X_test_scaled)

# avaliando o modelo
print("=== Avaliacao do Modelo ===")
print(f"Acuracia: {accuracy_score(y_test, y_pred):.4f}")
print()

print("Relatorio de Classificacao:")
print(classification_report(y_test, y_pred, target_names=['Negado', 'Aprovado']))

# matriz de confusao
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Negado', 'Aprovado'],
            yticklabels=['Negado', 'Aprovado'])
plt.title(f'Matriz de Confusao - KNN (K={melhor_k})')
plt.xlabel('Predito')
plt.ylabel('Real')
plt.tight_layout()
plt.savefig('matriz_confusao_knn.png')
plt.show()

# testando com um cliente manual pra ver se funciona
print("=== Testando com um cliente ficticio ===")

# cliente: renda 4500, score 650, 2 dividas
cliente_teste = pd.DataFrame({
    'renda_mensal': [4500],
    'score_credito': [650],
    'dividas_ativas': [2]
})

cliente_scaled = scaler.transform(cliente_teste)
resultado = modelo_knn.predict(cliente_scaled)[0]
probabilidade = modelo_knn.predict_proba(cliente_scaled)[0]

print(f"Renda: R$ 4.500 | Score: 650 | Dividas: 2")
print(f"Resultado: {'APROVADO' if resultado == 1 else 'NEGADO'}")
print(f"Probabilidade de aprovacao: {probabilidade[1]*100:.1f}%")
print()
print("O KNN funciona olhando os K vizinhos mais proximos do ponto")
print("e classificando com base na maioria desses vizinhos.")
