import numpy as np
class SVC:
    def__init__(self,C=0.1,n=0.001,epoch=1000):
        self.C=C
        self.eta=n
        self.epochs=epoch
        self.w=None
        self.b=0
        self.loss=[]

    def fit(self,X,y):
        n_samples=X.shape[0]
        n_features=X.shape[1]
        self.w=np.zeros(n_features)
        self.b=0
        self.loss=[]
        for iter in range(self.epochs):
            indices=np.permutation(n_samples)
            for i in indices:
                xi=X[i];
                yi=y[i]
                margin=yi*(np.dot(xi,self.w)+self.b)

                if margin>=1:
                    self.w=self.w-self.eta*self.w
                else:
                    self.w-=self.eta*(self.w-self.C*yi*xi)
                    self.b+=self.eta*self.C*yi
            scores=X@self.w+self.b
            hinge_loss=np.maximum(0,1-y*scores)
            loss=0.5*np.dot(self.w,self.w)+self.C*np.mean(hinge_loss)
            self.loss.append(loss)
        return self
    


