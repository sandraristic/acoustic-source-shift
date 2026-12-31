import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
class CNN:
    def __init__(s,f1=8,f2=16,ncls=5,seed=0,H=64,W=42):
        r=np.random.default_rng(seed); s.H=H//4*4; s.W=W//4*4
        he=lambda fan,*sh:(r.standard_normal(sh)*np.sqrt(2/fan)).astype(np.float32)
        s.p={'W1':he(9,9,f1),'b1':np.zeros(f1,np.float32),'W2':he(9*f1,9*f1,f2),'b2':np.zeros(f2,np.float32)}
        nfc=f2*(s.H//4)*(s.W//4); s.p['W3']=he(nfc,nfc,ncls); s.p['b3']=np.zeros(ncls,np.float32)
        s.m={k:np.zeros_like(v) for k,v in s.p.items()}; s.v={k:np.zeros_like(v) for k,v in s.p.items()}; s.t=0; s.classes=None
    @staticmethod
    def conv_f(x,W,b):
        N,C,H,Wd=x.shape; xp=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
        cols=swv(xp,(3,3),axis=(2,3))               # N,C,H,W,3,3
        cols=cols.transpose(0,2,3,1,4,5).reshape(N*H*Wd,C*9)
        out=cols@W+b; return out.reshape(N,H,Wd,-1).transpose(0,3,1,2),cols
    @staticmethod
    def conv_b(dout,cols,W,xshape):
        N,C,H,Wd=xshape; F=dout.shape[1]; d=dout.transpose(0,2,3,1).reshape(N*H*Wd,F)
        dW=cols.T@d; db=d.sum(0); dcols=(d@W.T).reshape(N,H,Wd,C,3,3)
        dxp=np.zeros((N,C,H+2,Wd+2),np.float32)
        for i in range(3):
            for j in range(3): dxp[:,:,i:i+H,j:j+Wd]+=dcols[:,:,:,:,i,j].transpose(0,3,1,2)
        return dxp[:,:,1:-1,1:-1],dW,db
    @staticmethod
    def pool_f(x):
        N,C,H,W=x.shape; r=x.reshape(N,C,H//2,2,W//2,2); out=r.max((3,5)); mask=(r==out[:,:,:,None,:,None]); mask=mask/mask.sum((3,5),keepdims=True)
        return out,mask
    @staticmethod
    def pool_b(d,mask,shape):
        return (mask*d[:,:,:,None,:,None]).reshape(shape)
    def fwd(s,x,train=False):
        x=x[:,None,:s.H,:s.W]; p=s.p
        z1,c1=s.conv_f(x,p['W1'],p['b1']); a1=np.maximum(z1,0); q1,m1=s.pool_f(a1)
        z2,c2=s.conv_f(q1,p['W2'],p['b2']); a2=np.maximum(z2,0); q2,m2=s.pool_f(a2)
        fl=q2.reshape(len(x),-1); lg=fl@p['W3']+p['b3']
        return lg,(x,c1,z1,a1.shape,m1,q1,c2,z2,a2.shape,m2,q2.shape,fl)
    def step(s,x,y,lr=2e-3,wd=1e-3):
        lg,(x0,c1,z1,s1,m1,q1,c2,z2,s2,m2,sq2,fl)=s.fwd(x); p=s.p; N=len(x)
        e=np.exp(lg-lg.max(1,keepdims=True)); pr=e/e.sum(1,keepdims=True); loss=-np.log(pr[np.arange(N),y]+1e-9).mean()
        d=pr; d[np.arange(N),y]-=1; d/=N; g={}
        g['W3']=fl.T@d+wd*p['W3']; g['b3']=d.sum(0); dfl=(d@p['W3'].T).reshape(sq2)
        da2=s.pool_b(dfl,m2,s2)*(z2>0); dq1,g['W2'],g['b2']=s.conv_b(da2,c2,p['W2'],q1.shape); g['W2']+=wd*p['W2']
        da1=s.pool_b(dq1,m1,s1)*(z1>0); _,g['W1'],g['b1']=s.conv_b(da1,c1,p['W1'],x0.shape); g['W1']+=wd*p['W1']
        s.t+=1
        for k in p:
            s.m[k]=0.9*s.m[k]+0.1*g[k]; s.v[k]=0.999*s.v[k]+0.001*g[k]**2
            p[k]-=lr*(s.m[k]/(1-0.9**s.t))/(np.sqrt(s.v[k]/(1-0.999**s.t))+1e-8)
        return loss
    def fit(s,X,y,epochs=20,bs=64,seed=0,lr=2e-3):
        s.classes=np.unique(y); yi=np.searchsorted(s.classes,y); r=np.random.default_rng(seed)
        for ep in range(epochs):
            idx=r.permutation(len(X)); 
            for i in range(0,len(X),bs): j=idx[i:i+bs]; s.step(X[j],yi[j],lr=lr*(0.5*(1+np.cos(np.pi*ep/epochs))))
        return s
    def predict(s,X):
        out=[]
        for i in range(0,len(X),256): out.append(s.fwd(X[i:i+256])[0].argmax(1))
        return s.classes[np.concatenate(out)]
if __name__=='__main__':
    # gradient check
    r=np.random.default_rng(1); X=r.standard_normal((4,16,12)).astype(np.float32); y=np.array([0,1,2,3])
    n=CNN(f1=2,f2=3,ncls=4,seed=2,H=16,W=12)
    def loss():
        lg,_=n.fwd(X); e=np.exp(lg-lg.max(1,keepdims=True)); pr=e/e.sum(1,keepdims=True); return -np.log(pr[np.arange(4),y]).mean()
    import copy
    base={k:v.copy() for k,v in n.p.items()}
    # analytic grads via step with lr=0 trick: recompute manually
    n.t=0; lg,cache=n.fwd(X)
    saved=copy.deepcopy(n.p); n.step(X,y,lr=1.0,wd=0.0)   # adam first step = lr*sign(g)
    sgn={k:np.sign(base[k]-n.p[k]) for k in base}; n.p={k:v.copy() for k,v in base.items()}
    bad=0;tot=0
    for k in ['W1','W2','W3']:
        it=np.ndindex(*n.p[k].shape)
        for ix in list(it)[::max(1,n.p[k].size//6)]:
            n.p[k][ix]+=1e-2; lp=loss(); n.p[k][ix]-=2e-2; lm=loss(); n.p[k][ix]+=1e-2
            ng=(lp-lm)/2e-2; tot+=1
            if abs(ng)>1e-4 and np.sign(ng)!=sgn[k][ix]: bad+=1
    print('sign mismatches',bad,'of',tot)
