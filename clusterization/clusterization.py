import numpy as np
import hdbscan
from hdbscan.validity import validity_index
from sklearn.preprocessing import StandartScaler

def Clustering(path):
    dataset = []

    with open(path, "r") as f:
        for line in f:
            if line.count(' ') > 0:
                parts = line.split()
                if parts[0].replace('.', '', 1).isdigit() and parts[1].replace('.', '', 1).isdigit():
                    dataset.append([float(parts[0]), float(parts[1])])

    dataset = np.array(dataset)

    X_scaled = StandartScaler().fit_transform(dataset)

    sopt = -1
    result = None
    best_m = 5

    for m in range(5, 100, 5):
        clusters = hdbscan.HDBSCAN(min_cluster_size=m).fit_predict(X_scaled)

        s = validity_index(X_scaled, clusters)
        if s > sopt:
            sopt = s
            result = clusters
            best_m = m


    return result