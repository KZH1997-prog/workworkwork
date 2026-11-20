import numpy as np
import statsmodels.api as sm
from scipy.special import logit

from binary_model import SEED


def auc_pairs(y,p):
 # Mean repeat-specific AUC, represented by all case-control comparisons.
 a=p[:,y==1]
 b=p[:,y==0]
 return ((a[:,:,None]>b[:,None,:])+.5*(a[:,:,None]==b[:,None,:])).mean(axis=0)

def boot_weights(y,B=5000):
 rng=np.random.default_rng(SEED)
 n1=int(y.sum());n0=len(y)-n1
 return rng.multinomial(n1,np.full(n1,1/n1),size=B),rng.multinomial(n0,np.full(n0,1/n0),size=B)

def boot_pair(mat,w):
 a,b=w
 return np.einsum('bi,bi->b',a@mat,b)/(a.sum(axis=1)*b.sum(axis=1))

def cal(y,p):
 z=logit(np.clip(p,1e-6,1-1e-6))
 m=sm.GLM(y,sm.add_constant(z),family=sm.families.Binomial()).fit()
 citl=sm.GLM(y,np.ones((len(y),1)),offset=z,family=sm.families.Binomial()).fit()
 return float(citl.params[0]),float(m.params[1]),float(m.params[0])
