import numpy as np

np.set_printoptions(precision=4, suppress=True)

x = np.array([
  np.array([0, 0]),
  np.array([1, 0]),
  np.array([0, 1]),
  np.array([1, 1]),
])
y = np.array([[0], [1], [1], [0]])


g = 0
loss = 10

while loss > 0.1:
  w = np.random.randn(2, 2)
  w2 = np.random.randn(2, 1)
  b = np.random.randn(1, 2)
  c = np.random.randn()
  for i in range(1000):
    h = np.maximum(0, x @ w + b)
    g = h @ w2 + c


    loss = ((g - y) ** 2).sum()
    grad = 2 * (g - y)
    grad_g_wrt_w2 = h.T @ grad
    grad_g_wrt_h = grad @ w2.T
    grad_g_wrt_h[h <= 0] = 0
    grad_h_wrt_w = x.T @ grad_g_wrt_h
    lr = 0.1

    
    w2 -= lr * grad_g_wrt_w2
    w -= lr * grad_h_wrt_w
    c -= lr * grad.sum()
    b -= lr * grad_g_wrt_h.sum(axis=0, keepdims=True)
  print(f"loss: {loss}")

print(g)
