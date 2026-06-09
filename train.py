from distutils.dep_util import newer_pairwise
from os import access

import numpy as np

from knn import Knn
from matplotlib.colors import ListedColormap
from sklearn import datasets
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# creates a color map where 0 is red 1 is green and 2 is blue
cmap = ListedColormap(['#FF0000','#00FF00','#0000FF'])

# loading the iris dataset
iris = datasets.load_iris()

# extracting the features and labels
X, y = iris.data, iris.target

# random_state is given to make sure the split is always the same, its a seed
# this helps in making sure the accuracy is not changing based on how the split happens everytime we run the code
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)


# plt.figure() # this is going to create an empty figure

# col contains on dimension of each example
# col 2 contains petal length
# col 3 contains petal width
# X[:,2] says give me complete col 2
# edgecolor = 'k = black. This is the boundary of each dot
# and s is the size of each dot

# plt.scatter(X[:,2],X[:,3], c=y, cmap=cmap, edgecolor='k', s=20)
# plt.show()

knn_object = Knn(k=5)
knn_object.fit(X_train, y_train)
predictions = knn_object.predict(X_test)
# print(predictions)
# print(y_test)


#### error rate
acc = np.sum(predictions == y_test) / len(y_test)
print("accuracy :", acc)