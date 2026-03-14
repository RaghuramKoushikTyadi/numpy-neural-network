import numpy as np

#data
X=np.array([
    [0,0],[0,1],[1,0],[1,1]
])

y=np.array([[0],[1],[1],[1]])

np.random.seed(18)
w1=np.random.randn(2,3)
b1=np.zeros((1,3))
w2=np.random.randn(3,1)
b2=np.zeros((1,1))

#X(4,2) and w1(2,3)->hidden(4,3); hidden(4,3) and w2(3,1)->out(4,1)

def relu(a):
    return np.maximum(0,a)

def sigmoid(a):
    return 1/(1+np.exp(-a)) #1/(1+e^-a)

def forward(X):
    z1=np.dot(X,w1)+b1
    a1=relu(z1)#hidden

    z2=np.dot(a1,w2)+b2
    a2=sigmoid(z2)#output

    return z1,a1,z2,a2

z1,a1,z2,a2=forward(X)#result

def loss_comp(y,a2):
    m=y.shape[0]
    loss=-(1/m)*np.sum(
        y*np.log(a2)+(1-y)*np.log(1-a2)  #binary cross entropy(0 or 1)
        )
    return loss

loss=loss_comp(y,a2)
print(f"Loss: {loss}")

def backward(X,y,z1,a1,z2,a2):
    m=X.shape[0]
    #output(sigmoid)
    dz2=a2-y
    dw2=(1/m)*np.dot(a1.T,dz2)
    db2=(1/m)*np.sum(dz2,axis=0,keepdims=True)
    #hidden(ReLE)
    da1=np.dot(dz2,w2.T)
    dz1=da1*(z1>0)
    dw1=(1/m)*np.dot(X.T,dz1)
    db1=(1/m)*np.sum(dz1,axis=0,keepdims=True)

    return dw1,db1,dw2,db2

def grad_desc(dw1,db1,dw2,db2,lr):
    global w1,b1,w2,b2
    w1=w1-lr*dw1
    w2=w2-lr*dw2
    b1=b1-lr*db1
    b2=b2-lr*db2
#forward_prop->loss_comp->backward_prop->grad_desc->repeat(10000 epoch)
lr=0.1

for epoch in range(10000):
    z1,a1,z2,a2=forward(X)
    loss=loss_comp(y,a2)
    dw1,db1,dw2,db2=backward(X,y,z1,a1,z2,a2)
    grad_desc(dw1,db1,dw2,db2,lr)

    if epoch%1000==0:
        print("Loss: ",loss)

_,_,_,preds=forward(X)
print(preds)
