import sys
import numpy as np
filename = sys.argv[1]
X = []
Y = []
with open(filename, 'r') as f:
    for line in f.readlines():
        xt,yt = [float(x) for x in line.strip().split(',')]
        X.append(xt)
        Y.append(yt)
num_training = int(0.8 * len(X))
num_test = len(X) - num_training

X_train = np.array(X[:num_training]).reshape((num_training, 1))
Y_train = np.array(Y[:num_training])

X_test = np.array(X[num_training:]).reshape((num_test, 1))
Y_test = np.array(Y[num_training:])

from sklearn import linear_model
regressor = linear_model.LinearRegression()
regressor.fit(X_train, Y_train)

import matplotlib.pyplot as plt
Y_train_pred = regressor.predict(X_train)
plt.figure()
plt.scatter(X_train, Y_train, color='green')
plt.plot(X_train, Y_train_pred, color='black', linewidth=4)
plt.title('Training set')
plt.show()

