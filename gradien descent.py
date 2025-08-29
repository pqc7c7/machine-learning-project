import math
import numpy as np
import matplotlib.pyplot as plt

w = 0
b = 0

x_train = np.array([0,100,300])
y_train = np.array([0,100,300])

def compute_cost(x,y,w,b):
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

def compute_gradient(x,y,w,b):
	'''
	x: array of x
	y: array of y
	w: w
	b: b
	return dj_dw,dj_db
	'''
	m = x.shape[0]
	dj_dw = 0
	dj_db = 0
	#加就完事了
	for i in range(m):
		f_wb = w*x[i]+b
		dj_dwi = (f_wb-y[i])*x[i]
		dj_dbi = f_wb-y[i]
		dj_dw += dj_dwi
		dj_db += dj_dbi
	dj_dw = 1/m * dj_dw
	dj_db = 1/m * dj_db

	return dj_dw,dj_db

def gradient_descent(x,y,a,w_in,b_in,i_num,cost_function,gradient_function):
	

	w = w_in
	b = b_in
	J_list = []
	a_list = []

	for i in range(i_num):
		dj_dw,dj_db = compute_gradient(x,y,w,b)
		w = w - a*dj_dw
		b = b - a*dj_db

		if i < 1000:
			J_list.append(cost_function(x,y,w,b))
			a_list.append((w,b))

		if i% math.ceil(i_num/10) == 0:
			print(f"Iteration {i:4}: Cost {J_list[-1]:0.2e} ",
                  f"dj_dw: {dj_dw: 0.3e}, dj_db: {dj_db: 0.3e}  ",
                  f"w: {w: 0.3e}, b:{b: 0.5e}")


	return w,b,J_list,a_list

alpha = 0.00002
iterater = 1000

a,b,J_list,a_list = gradient_descent(x_train,y_train,alpha,w,b,iterater,compute_cost,compute_gradient)

# plot cost versus iteration  
fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12,4))
ax1.plot(J_list[:100])
ax2.plot(100 + np.arange(len(J_list[100:])), J_list[100:])
ax1.set_title("Cost vs. iteration(start)");  ax2.set_title("Cost vs. iteration (end)")
ax1.set_ylabel('Cost')            ;  ax2.set_ylabel('Cost') 
ax1.set_xlabel('iteration step')  ;  ax2.set_xlabel('iteration step') 
plt.show()

# c = cost(x_train,y_train,w,b)
# print(f'the cost of w:{w} and b:{b} is {c}')
# pre_y = predict(x_train,w,b)
# plt.plot(x_train, pre_y, c='r')
# plt.show()