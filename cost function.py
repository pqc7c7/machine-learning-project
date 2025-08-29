import numpy as np
import matplotlib.pyplot as plt

w = 1
b = -10

x_train = np.array([0,100,300])
y_train = np.array([0,100,300])

def cost(x,y,w,b):
	m = x.shape[0]
	cost_sum = 0
	for i in range(m):
		f_wb = w*x[i]+b
		cost = (f_wb - y[i])**2
		cost_sum = cost_sum + cost
	total_cost = 1/(2*m)*cost_sum
	return total_cost

def predict(x,w,b):
	m = x.shape[0]
	pre_y = np.zeros(m)
	for i in range(m):
		pre_y[i] = w * x[i] + b

	return pre_y

c = cost(x_train,y_train,w,b)
print(f'the cost of w:{w} and b:{b} is {c}')
# pre_y = predict(x_train,w,b)
# plt.plot(x_train, pre_y, c='r')
# plt.show()