"""Small second-derivative algebra for renormalized effective potentials.

The matrix trace rule remains finite at degenerate eigenvalues. This is
essential for Goldstones and for hierarchical singlet backgrounds.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Jet:
    value: float
    grad: np.ndarray
    hess: np.ndarray

    @classmethod
    def constant(cls, value, n):
        return cls(float(value), np.zeros(n), np.zeros((n,n)))

    @classmethod
    def variable(cls, value, i, n):
        ans=cls.constant(value,n); ans.grad[i]=1.; return ans

    def cast(self, x):
        return x if isinstance(x,Jet) else Jet.constant(x,len(self.grad))

    def __add__(self, other):
        o=self.cast(other); return Jet(self.value+o.value,self.grad+o.grad,self.hess+o.hess)
    __radd__=__add__
    def __neg__(self): return Jet(-self.value,-self.grad,-self.hess)
    def __sub__(self, other): return self+-self.cast(other)
    def __rsub__(self, other): return self.cast(other)+-self
    def __mul__(self, other):
        o=self.cast(other)
        return Jet(self.value*o.value,self.grad*o.value+o.grad*self.value,
                   self.hess*o.value+o.hess*self.value+np.outer(self.grad,o.grad)+np.outer(o.grad,self.grad))
    __rmul__=__mul__
    def __truediv__(self, other): return self*self.cast(other).power(-1)
    def __rtruediv__(self, other): return self.cast(other)*self.power(-1)
    def __pow__(self, p): return self.power(p)
    def power(self,p):
        if self.value<=0 and not float(p).is_integer(): raise ValueError('Nonpositive fractional Jet power')
        if p==0:return Jet.constant(1,len(self.grad))
        if p==1:return self
        return compose(self, self.value**p,p*self.value**(p-1),p*(p-1)*self.value**(p-2))


def compose(x,value,first,second):
    return Jet(float(value),first*x.grad,first*x.hess+second*np.outer(x.grad,x.grad))


def trace_function(matrix, function):
    """Tr f(M), with function(z) returning f, f', f'' of mass-squared z."""
    n=len(matrix[0][0].grad); size=len(matrix)
    v=np.array([[x.value for x in row] for row in matrix])
    d=np.array([[x.grad for x in row] for row in matrix])
    h=np.array([[x.hess for x in row] for row in matrix])
    eig,U=np.linalg.eigh(v)
    f=np.array([function(float(z)) for z in eig])
    dm=np.einsum('pi,pqa,qj->ija',U,d,U)
    hm=np.einsum('pi,pqab,qj->ijab',U,h,U)
    grad=np.einsum('i,iia->a',f[:,1],dm)
    hess=np.einsum('i,iiab->ab',f[:,1],hm)
    for i in range(size):
        for j in range(size):
            gap=eig[i]-eig[j]
            dd=(f[i,1]-f[j,1])/gap if abs(gap)>1e-8*max(1,abs(eig[i]),abs(eig[j])) else .5*(f[i,2]+f[j,2])
            hess+=dd*np.outer(dm[i,j],dm[j,i])
    return Jet(float(f[:,0].sum()),grad,(hess+hess.T)/2)


def cw_function(z,Q,c=1.5,ir_mass=1.):
    """Real CW kernel with a stated smooth IR regulator, z=m^2.

    f=z^2[log(sqrt(z^2+m_IR^4)/Q^2)-c]/(64 pi^2).
    The same regulated function is used in the potential and counterterms.
    """
    a=float(ir_mass)**4; den=z*z+a
    log=.5*np.log(den)-2*np.log(Q); pref=1/(64*np.pi**2)
    return np.array([z*z*(log-c),2*z*(log-c)+z**3/den,
                     2*(log-c)+5*z*z/den-2*z**4/den**2])*pref


def taylor_subtraction(x,reference):
    """Minus the linear/quadratic Taylor polynomial; irrelevant constant omitted."""
    ans=Jet.constant(0,len(x))
    for i,xi in enumerate(x):
        ans-=reference.grad[i]*xi
        for j,xj in enumerate(x):ans-=.5*reference.hess[i,j]*xi*xj
    return ans
