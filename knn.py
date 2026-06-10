"""
- takes the input
- computes distances between the input and training examples
- returns the label of majority element of k nearest neighbors
"""
import numpy as np
from collections import Counter

def euclidian_distance(x1, x2):
    return np.sqrt( np.sum ((x1-x2)**2))

class Knn:
    def  __init__(self, k):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict_single_input(self, input):

        distances = []
        for index, training_example in enumerate(self.X_train):
            current_distance = euclidian_distance(input, training_example)
            distances.append([current_distance, index])

        distances.sort(key = lambda x:x[0])
        k_nearest_nbrs = []

        for i in range(self.k):
            k_nearest_nbrs.append(self.y_train[distances[i][1]])

        return Counter(k_nearest_nbrs).most_common()[0][0]

    def predict(self, X):

        predictions = []
        for example in X:
            predictions.append(self.predict_single_input(example))
        return predictions
