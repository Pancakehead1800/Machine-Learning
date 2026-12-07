""" k-Means Clustering Algorithm """

import numpy as np

class KMeans:
    def __init__(self, k):
        self.k = k
        self.centroids = np.array(k)
        pass