import numpy as np
from collections import Counter

def compute_euclidean_dist(point1, point2):
    return np.sqrt( np.sum( (point1 - point2) ** 2))

class Knn:
    def __init__(self, k):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict_single_example(self, x):

        # step 1 : Compute distance from x to every training example
        distances = []
        for index, training_example in enumerate(self.X_train):
            dist = compute_euclidean_dist(x, training_example)
            distances.append([dist, index])

        # step 2 : Sort them by this distance (ascending)
        distances.sort(key = lambda value:value[0])

        # step 3 : pick top k out of these
        nearest_neighbors_labels = []
        for i in range(self.k):
            label_index = distances[i][1]
            nearest_neighbors_labels.append(self.y_train[label_index]) # because the nbs are in training dataset, hence we use their labels

        # step 4 : return the most common label
        return Counter(nearest_neighbors_labels).most_common()[0][0]

    def predict(self, X):

        predictions = []
        # X contains alot of examples and not just one
        for example in X:
            predictions.append(self.predict_single_example(example))

        return predictions
