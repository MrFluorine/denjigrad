from denjigrad.dengrad import Tensor
from denjigrad.nn import Linear, MLP
X = [
    Tensor([[0.0],[0.0]], requires_grad=False),
    Tensor([[0.0],[1.0]], requires_grad=False),
    Tensor([[1.0],[0.0]], requires_grad=False),
    Tensor([[1.0],[1.0]], requires_grad=False),
]

Y = [
    Tensor([[0.0]], requires_grad=False),
    Tensor([[1.0]], requires_grad=False),
    Tensor([[1.0]], requires_grad=False),
    Tensor([[0.0]], requires_grad=False),
]

model = MLP([2, 4, 1], nonlinearity='relu')
print(model)
lr = 0.01

for epoch in range(1000):

    model.zero_grad()

    total_loss = Tensor(0.0, requires_grad=True)

    for x, y in zip(X, Y):
        pred = model(x)
        loss = ((pred - y) * (pred - y)).mean()
        total_loss = total_loss + loss

    total_loss.backward()

    for param in model.parameters():
        param.data -= lr * param.grad
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss.data}")    

# After training, let's see the predictions
print("\nPredictions after training:")
for x in X:
    pred = model(x)
    print(f"Input: {x.data.flatten()}, Predicted: {pred.data.flatten()}")