import numpy as np
import matplotlib.pyplot as plt

w = 3
b = 100

x_train = np.array([0,100,300])
y_train = np.array([0,1000,4000])

def predict(x,w,b):
	m = x.shape[0]
	pre_y = np.zeros(m)
	for i in range(m):
		pre_y[i] = w * x[i] + b

	return pre_y

pre_y = predict(x_train,w,b)
plt.plot(x_train, pre_y, c='r')
plt.show()