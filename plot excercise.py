import numpy as np
import matplotlib.pyplot as plt

w = 100
b = 100

x_train = np.array([100,300])
y_train = np.array([1000,4000])

plt.plot(x_train,y_train,c='r',label='meow')
plt.title('my first plot')
plt.xlabel('lalala')
plt.ylabel('hahaha')
plt.legend()
plt.show()