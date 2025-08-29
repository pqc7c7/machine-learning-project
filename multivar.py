import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 引入 3D 模块
from matplotlib.animation import FuncAnimation


w = np.array([1,2])
b = 0

x_train = np.array([[0,50],
	[50,100],
	[150,250]])
y_train = np.array([0,100,300])

def compute_cost(x,y,w,b):
	m = x.shape[0]
	cost_sum = 0
	for i in range(m):
		f_wb = np.dot(w,x[i])+b
		cost = (f_wb - y[i])**2
		cost_sum = cost_sum + cost
	total_cost = 1/(2*m)*cost_sum
	return total_cost

def predict(x,w,b):
	m = x.shape[0]
	pre_y = np.zeros(m)
	for i in range(m):
		pre_y[i] = np.dot(x[i],w) + b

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
	n = w.shape[0]
	dj_dw = np.array([0,0])
	dj_db = 0

	#加就完事了
	for i in range(m):
		f_wb = np.dot(w,x[i])+b
		for j in range(n):
			dj_dwi = (f_wb-y[i])*x[i][j]
			dj_dw[j] += dj_dwi

		dj_dbi = f_wb-y[i]
		dj_db += dj_dbi
	dj_dw = 1/m * dj_dw
	dj_db = 1/m * dj_db

	return dj_dw,dj_db

def gradient_descent(x,y,a,w_in,b_in,i_num,cost_function,gradient_function):
	

	w = w_in
	b = b_in
	n = w.shape[0]
	J_list = []
	a_list = []

	for i in range(i_num):
		dj_dw,dj_db = compute_gradient(x,y,w,b)
		for j in range(n):
			w[j] = w[j] - a*dj_dw[j]
		b = b - a*dj_db

		if i < i_num:
			J_list.append(cost_function(x,y,w,b))
			a_list.append((w,b))

		if i% math.ceil(i_num/10) == 0:
			print(f"Iteration {i:4}: Cost {J_list[-1]:0.2e} ",
                  f"dj_dw: {dj_dw}, dj_db: {dj_db: 0.3e}  ",
                  f"w: {w}, b:{b: 0.5e}")


	return w,b,J_list,a_list

alpha = 0.00006
iterater = 50000

w,b,J_list,a_list = gradient_descent(x_train,y_train,alpha,w,b,iterater,compute_cost,compute_gradient)

# plot cost versus iteration 
# fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12,4))
# ax1.plot(J_list[100:])
# ax2.plot(100 + np.arange(len(J_list[100:])), J_list[100:])
# ax1.set_title("Cost vs. iteration(start)");  ax2.set_title("Cost vs. iteration (end)")
# ax1.set_ylabel('Cost')            ;  ax2.set_ylabel('Cost') 
# ax1.set_xlabel('iteration step')  ;  ax2.set_xlabel('iteration step') 
# plt.show()

plt.plot(100 + np.arange(len(J_list[100:])), J_list[100:])
plt.title("Cost vs. iteration(end)")
plt.ylabel('Cost')  
plt.xlabel('iteration step') 
plt.show()

# c = cost(x_train,y_train,w,b)
# print(f'the cost of w:{w} and b:{b} is {c}')
# pre_y = predict(x_train,w,b)
# plt.plot(x_train, pre_y, c='r')
# plt.show()

# fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12,4))

# pre_y = predict(x_train,w,b)

# ax1.plot(x_train[:,0],pre_y)
# ax1.scatter(x_train[:,0],y_train)
# ax2.plot(x_train[:,1],pre_y)
# ax2.scatter(x_train[:,1],y_train)
# plt.show()

# 创建 3D 图
# fig = plt.figure(figsize=(10, 7))
# ax = fig.add_subplot(111, projection='3d')

# # 把训练数据拆出来
# x1 = x_train[:, 0]
# x2 = x_train[:, 1]
# y = y_train

# # 绘制实际点
# ax.scatter(x1, x2, y, color='blue', label='Training Data')

# # 创建网格，用于画预测平面
# x1_grid, x2_grid = np.meshgrid(
#     np.linspace(min(x1), max(x1), 10),
#     np.linspace(min(x2), max(x2), 10)
# )

# # 计算对应的预测值 z = w1 * x1 + w2 * x2 + b
# z = w[0] * x1_grid + w[1] * x2_grid + b

# # 绘制预测平面
# ax.plot_surface(x1_grid, x2_grid, z, alpha=0.5, cmap='viridis', label='Prediction Plane')

# # 设置标签
# ax.set_xlabel("x1")
# ax.set_ylabel("x2")
# ax.set_zlabel("y")
# ax.set_title("3D Linear Regression Fit")

# plt.legend()
# plt.show()


# # 拆出特征
# x1 = x_train[:, 0]
# x2 = x_train[:, 1]
# y = y_train

# # 网格面数据
# x1_grid, x2_grid = np.meshgrid(
#     np.linspace(min(x1), max(x1), 10),
#     np.linspace(min(x2), max(x2), 10)
# )
# z = w[0] * x1_grid + w[1] * x2_grid + b

# # 创建图形和 3D 轴
# fig = plt.figure(figsize=(10, 7))
# ax = fig.add_subplot(111, projection='3d')

# # 绘制静态部分（训练数据和拟合面）
# scatter = ax.scatter(x1, x2, y, color='blue', label='Training Data')
# surface = ax.plot_surface(x1_grid, x2_grid, z, alpha=0.5, cmap='viridis')

# # 设置标签
# ax.set_xlabel("x1")
# ax.set_ylabel("x2")
# ax.set_zlabel("y")
# ax.set_title("3D Linear Regression Fit")

# # 设置动画函数：每一帧旋转一点
# def update(frame):
#     ax.view_init(elev=30, azim=frame)  # 每次旋转 azim 角度
#     return fig,

# # 创建动画（旋转0~360度）
# ani = FuncAnimation(fig, update, frames=np.arange(0, 360, 2), interval=100)

# plt.show()
