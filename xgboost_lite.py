#!/usr/bin/env python3
"""Gradient boosting — regression with decision stumps."""

class Stump:
    def __init__(self,f=0,t=0,l=0,r=0): self.f=f;self.t=t;self.l=l;self.r=r
    def predict(self,x): return self.l if x[self.f]<=self.t else self.r

class GBRegressor:
    def __init__(self, n_trees=50, lr=0.1): self.n=n_trees;self.lr=lr;self.trees=[];self.base=0
    def fit(self, X, y):
        n=len(X);self.base=sum(y)/n;residuals=list(y)
        residuals=[y[i]-self.base for i in range(n)]
        for _ in range(self.n):
            best_loss,s=float('inf'),Stump()
            d=len(X[0])
            for f in range(d):
                vals=sorted(set(X[i][f] for i in range(n)))
                for vi in range(len(vals)-1):
                    t=(vals[vi]+vals[vi+1])/2
                    li=[i for i in range(n) if X[i][f]<=t]
                    ri=[i for i in range(n) if X[i][f]>t]
                    if not li or not ri: continue
                    lm=sum(residuals[i] for i in li)/len(li)
                    rm=sum(residuals[i] for i in ri)/len(ri)
                    loss=sum((residuals[i]-lm)**2 for i in li)+sum((residuals[i]-rm)**2 for i in ri)
                    if loss<best_loss: best_loss=loss;s=Stump(f,t,lm,rm)
            self.trees.append(s)
            for i in range(n): residuals[i]-=self.lr*s.predict(X[i])
    def predict(self,x):
        return self.base+self.lr*sum(t.predict(x) for t in self.trees)

def main():
    X=[[i] for i in range(10)];y=[i*2+1 for i in range(10)]
    gb=GBRegressor(50,0.3);gb.fit(X,y)
    print(f"Predict [5]:{gb.predict([5]):.2f}, true:11")

if __name__=="__main__":main()
