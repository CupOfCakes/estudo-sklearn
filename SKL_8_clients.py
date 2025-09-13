import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

data = {
    "Idade": np.random.randint(18, 65, 100),
    "Renda Anual (k)": np.random.randint(15, 100, 100),
    "Gasto em Loja (k)": np.random.randint(1, 50, 100)
}

df = pd.DataFrame(data)

scaler = StandardScaler()
scaler_data = scaler.fit_transform(df)

k_means = KMeans(n_clusters=5, random_state=4)
df['Cluster'] = k_means.fit_predict(scaler_data)

plt.figure(figsize=(10, 7))
for cluster in df['Cluster'].unique():
    cluster_data = df[df['Cluster'] == cluster]
    plt.scatter(cluster_data['Renda Anual (k)'], cluster_data['Gasto em Loja (k)'], label=f"Cluster: {cluster}")

plt.xlabel("Renda Anual (k)")
plt.ylabel("Gasto em Loja (k)")
plt.legend()
plt.title("Agrupamento de Clientes por Gasto")
plt.show()
