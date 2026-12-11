"""Landau-gauge CW+finite-CT+RG+one-loop thermal/ring comparator.

Input masses are matched as zero-momentum curvature masses, not a claim of
complete on-shell self-energy matching. SM inputs, gauge, IR prescription,
running scale, and Arnold-Espinosa resummation are exposed in the config.
"""
from __future__ import annotations
from dataclasses import asdict
from functools import lru_cache
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.special import kv, gamma, zeta
from ..effective_potential import Jet, compose, trace_function, cw_function, taylor_subtraction
from .model import PortalCouplings

LOOP_REVISION='v0350_portal_CW_CT_RG_AE_curvature_v1'


def beta_functions(y):
    """One-loop MSbar O(4)xO(2) betas; top-only SM Yukawa approximation.

    V=lambdaH(HdagH)^2+lambdaS|S|^4+kappa HdagH|S|^2.
    Mass entries are the positive mu^2 of V=-mu^2 phi^2/2+... .
    Last entry integrates gamma_H; fields at Q are exp(-int gamma_H) phi.
    """
    lH,lS,k,g,gp,gs,yt,mH,mS,logZ=y
    p=16*np.pi**2
    A=6*yt**2-4.5*g*g-1.5*gp*gp
    return np.array([
        24*lH*lH+k*k+2*A*lH-6*yt**4+3/8*(2*g**4+(g*g+gp*gp)**2),
        20*lS*lS+2*k*k,
        k*(4*k+12*lH+8*lS+A),
        -19/6*g**3,41/6*gp**3,-7*gs**3,
        yt*(4.5*yt**2-2.25*g*g-17/12*gp*gp-8*gs*gs),
        (12*lH+A)*mH+2*k*mS,8*lS*mS+4*k*mH,
        3*yt*yt-2.25*g*g-.75*gp*gp])/p


@lru_cache(maxsize=32768)
def thermal_function(y,fermion=False):
    """J_B/F and first two y derivatives, y=m^2/T^2.

    Positive masses use the convergent Bessel sum. Near zero and for
    tachyonic masses use the convergent high-T series with real continuation.
    Large tachyonic excursions are rejected, not clipped to a stable mass.
    """
    y=float(y)
    if y < -8.:raise ValueError('Thermal real-continuation domain y<-8; branch requires another treatment')
    if y <= 1.5:
        ay=max(abs(y),1e-16)
        a=(np.pi**2 if fermion else 16*np.pi**2)*np.exp(1.5-2*np.euler_gamma)
        if fermion:
            value=7*np.pi**4/360-np.pi**2*y/24
            first=-np.pi**2/24; second=0.
        else:
            value=-np.pi**4/45+np.pi**2*y/12
            first=np.pi**2/12;second=0.
            if y>0:
                value-=np.pi*y**1.5/6;first-=np.pi*np.sqrt(y)/4
                second-=np.pi/(8*np.sqrt(y))
        L=np.log(ay/a)
        value-=y*y*L/32;first-=y*(2*L+1)/32;second-=(2*L+3)/32
        for l in range(1,17):
            if fermion:
                coeff=-np.pi**3.5/4*((-1)**l)*zeta(2*l+1)*gamma(l+.5)/math.factorial(l+2)*(1-2**(-2*l-1))/np.pi**(2*l+4)
            else:
                coeff=-2*np.pi**3.5*((-1)**l)*zeta(2*l+1)*gamma(l+.5)/math.factorial(l+2)/(4*np.pi**2)**(l+2)
            power=l+2
            value+=coeff*y**power;first+=power*coeff*y**(power-1)
            second+=power*(power-1)*coeff*y**(power-2)
        return float(value),float(first),float(second)
    if y>1e6:return 0.,0.,0.
    r=np.sqrt(y); n=np.arange(1,max(8,int(42/r)+1),dtype=float)
    sign=(-1.)**(n+1) if fermion else -np.ones_like(n)
    value=np.sum(sign*y*kv(2,n*r)/n**2)
    first=np.sum(-sign*r*kv(1,n*r)/(2*n))
    second=np.sum(sign*kv(0,n*r)/4)
    return float(value),float(first),float(second)


def positive_power32(z):
    if z<=0:return (0.,0.,0.)
    r=np.sqrt(z);return z*r,1.5*r,.75/r


class PortalEffectivePotential:
    def __init__(self,point,config,Tmax=1e4):
        self.point=point;self.config=config; self.c=point.couplings()
        self.Q0=float(config.reference_scale or max(point.mh,point.mK))
        self.y0=np.array([self.c.lambda_H,self.c.lambda_S,self.c.kappa,config.g,config.gp,config.gs,config.yt,self.c.mu_H_sq,self.c.mu_S_sq,0.])
        maxQ=max(self.Q0,float(Tmax)*config.scale_factor)
        if config.rg_improvement and maxQ>self.Q0:
            self.rg=solve_ivp(lambda t,y:beta_functions(y),(0.,np.log(maxQ/self.Q0)),self.y0,
                              rtol=1e-9,atol=1e-24,dense_output=True)
            if not self.rg.success:raise RuntimeError('Portal RG evolution failed: '+self.rg.message)
        else:self.rg=None
        self.reference=self.cw([0.,0.],self.y0,self.Q0)

    def running(self,T):
        Q=max(self.Q0,float(T)*self.config.scale_factor)
        y=self.y0.copy() if self.rg is None else self.rg.sol(np.log(Q/self.Q0))
        if min(y[0],y[1])<=0 or y[2]<=-2*np.sqrt(y[0]*y[1]) or max(abs(y[:7]))>=4*np.pi:
            raise RuntimeError('Portal RG flow leaves perturbative/BFB domain')
        return Q,y

    def fields(self,coordinates,y):
        p=self.point; x=Jet.variable(coordinates[0],0,2);z=Jet.variable(coordinates[1],1,2)
        Z=np.exp(-2*y[9]);h2=Z*(p.v*p.v+2*p.v*x);s2=p.vS*p.vS+2*p.vS*z
        return x,z,h2,s2,Z

    def scalar_blocks(self,coordinates,y,PiH=0.,PiS=0.):
        x,z,h2,s2,Z=self.fields(coordinates,y)
        lH,lS,k,_,_,_,_,mH,mS,_=y
        gh=-mH+lH*h2+.5*k*s2
        ga=-mS+lS*s2+.5*k*h2
        # Use canonical h,s entries; off-diagonal derivatives at h=0 are
        # handled by taking the limit in invariant coordinates in evaluate().
        hs=(h2*s2).power(.5)
        matrix=[[gh+2*lH*h2+PiH,k*hs],[k*hs,ga+2*lS*s2+PiS]]
        return matrix,gh+PiH,ga+PiS

    def cw(self,coordinates,y,Q):
        p=self.point; x,z,h2,s2,Z=self.fields(coordinates,y)
        mat,gh,ga=self.scalar_blocks(coordinates,y)
        fun=lambda a: cw_function(a,Q,1.5,self.config.goldstone_ir_mass)
        result=trace_function(mat,fun)
        for dof,m2 in [(3,gh),(1,ga)]:result+=dof*compose(m2,*fun(m2.value))
        for dof,m2,c in [(6,y[3]**2*h2/4,5/6),(3,(y[3]**2+y[4]**2)*h2/4,5/6),(-12,y[6]**2*h2/2,1.5)]:
            result+=dof*compose(m2,*cw_function(m2.value,Q,c,self.config.goldstone_ir_mass))
        return result

    def evaluate(self,coordinates,T):
        # The invariant-coordinate boundary is evaluated at its analytic limit.
        p=self.point; coords=np.array(coordinates,float)
        coords[0]=max(coords[0],-p.v/2+1e-7)
        coords[1]=max(coords[1],-p.vS/2+1e-7)
        Q,y=self.running(T);x,z,h2,s2,Z=self.fields(coords,y)
        lH,lS,k,g,gp,gs,yt,mH,mS,_=y
        tree=(p.v*Z*(-(mH-self.y0[7])+(lH*Z-self.y0[0])*p.v**2+(k-self.y0[2])*p.vS**2/2)*x
              +p.vS*(-(mS-self.y0[8])+(lS-self.y0[1])*p.vS**2+(k*Z-self.y0[2])*p.v**2/2)*z
              +lH*(p.v*Z*x)**2+lS*(p.vS*z)**2+k*(p.v*Z*x)*(p.vS*z))
        ct=taylor_subtraction([Z*x+p.v*(Z-1)/2,z],self.reference)
        ans=tree+ct+self.cw(coords,y,Q)
        if T==0:return ans
        mat,gh,ga=self.scalar_blocks(coords,y)
        def tf(a,fermion=False):
            f,f1,f2=thermal_function(float(a/T**2),fermion)
            return np.array([T**4*f,T*T*f1,f2])/(2*np.pi**2)
        ans+=trace_function(mat,tf)
        for dof,m2 in [(3,gh),(1,ga),(6,g*g*h2/4),(3,(g*g+gp*gp)*h2/4)]:
            ans+=dof*compose(m2,*tf(m2.value))
        mt2=yt*yt*h2/2;ans-=12*compose(mt2,*tf(mt2.value,True))
        if self.config.daisy:
            PiH=((3*g*g+gp*gp)/16+lH/2+yt*yt/4+k/12)*T*T
            PiS=(lS/3+k/6)*T*T
            dressed,dgh,dga=self.scalar_blocks(coords,y,PiH,PiS)
            ring=trace_function(dressed,positive_power32)-trace_function(mat,positive_power32)
            for dof,a,b in [(3,dgh,gh),(1,dga,ga),(2,g*g*h2/4+11*g*g*T*T/6,g*g*h2/4)]:
                ring+=dof*(compose(a,*positive_power32(a.value))-compose(b,*positive_power32(b.value)))
            zero=Jet.constant(0,2)
            neutral=[[g*g*h2/4+11*g*g*T*T/6,-g*gp*h2/4],[-g*gp*h2/4,gp*gp*h2/4+11*gp*gp*T*T/6]]
            bare=[[g*g*h2/4,-g*gp*h2/4],[-g*gp*h2/4,gp*gp*h2/4]]
            ring+=trace_function(neutral,positive_power32)-trace_function(bare,positive_power32)
            ans-=T/(12*np.pi)*ring
        return ans

    def matching_audit(self):
        p=self.point;res=self.evaluate([0.,0.],0.)
        target=np.array([[2*self.c.lambda_H*p.v**2,self.c.kappa*p.v*p.vS],
                         [self.c.kappa*p.v*p.vS,2*self.c.lambda_S*p.vS**2]])
        return dict(tadpole_GeV3=res.grad.tolist(),curvature_matrix_GeV2=res.hess.tolist(),
                    target_matrix_GeV2=target.tolist(),relative_matrix_residual=float(np.max(abs(res.hess-target))/np.max(abs(target))),
                    counterterm_linear_GeV3=(-self.reference.grad).tolist(),counterterm_quadratic_GeV2=(-self.reference.hess).tolist(),
                    matching='finite tadpole and zero-momentum curvature matching; no pole self-energy claim',
                    gauge='Landau',goldstone_ir_mass_GeV=self.config.goldstone_ir_mass,reference_scale_GeV=self.Q0)

    def minimum(self,T,start=None):
        p=self.point
        if T<1e-3:
            # Analytic low-T endpoint: possible scalar thermal mass shifts are
            # bounded by T^2/m_h,K^2. Exposed rather than hiding numerical noise.
            res=self.evaluate([0.,0.],0.)
            return np.array([0.,0.]),res,dict(low_T_asymptotic=True,bound_T2_over_min_mass2=(T/min(p.mh,p.mK))**2)
        scale=max(p.v**4,T**4,1.)
        bounds=[(-p.v/2+1e-7,max(4*p.v,T*T/p.v)),(-p.vS/2+1e-7,max(p.vS,T*T/p.vS))]
        initial=[np.array([0.,0.]),np.array([-p.v/2+1e-7,0.])]
        if start is not None:initial.insert(0,np.asarray(start))
        found=[]
        def fun(c):
            try:r=self.evaluate(c,T);return r.value/scale,r.grad/scale
            except ValueError:return 1e100,np.zeros(2)
        # Per-coordinate scaling equalizes the local tree Hessian.
        factors=np.array([p.v**2/max(p.mh,1.),p.v**2/max(p.mK,1.)])
        bscaled=[(a/f,b/f) for (a,b),f in zip(bounds,factors)]
        for seed in initial:
            def objective(u):
                v,g=fun(u*factors);return v,g*factors
            fit=minimize(objective,np.clip(seed/factors,[b[0] for b in bscaled],[b[1] for b in bscaled]),jac=True,bounds=bscaled,
                         method='L-BFGS-B',options=dict(ftol=2e-14,gtol=1e-10,maxiter=250))
            coords=fit.x*factors
            if fit.fun<1e90:
                res=self.evaluate(coords,T)
                active=coords[0]<=bounds[0][0]+1e-5
                residual=res.grad.copy()
                if active:residual[0]=min(residual[0],0.)
                norm=float(np.max(abs(residual)*factors)/scale)
                if norm<3e-5:found.append((res.value,coords,res,norm))
        if not found:raise RuntimeError(f'One-loop thermal minimization failed at T={T:g}')
        _,coords,res,norm=min(found,key=lambda q:q[0])
        return coords,res,dict(low_T_asymptotic=False,stationarity_residual=norm,competing_seeds=len(found))


def build_radiative_history(T,point,config):
    from .thermal import PortalThermalHistory,thermal_coefficients
    T=np.asarray(T,float)
    ep=PortalEffectivePotential(point,config,float(np.max(T)))
    rows=[];previous=np.array([[point.cos_theta,point.sin_theta],[-point.sin_theta,point.cos_theta]])
    v=np.zeros_like(T);s=np.zeros_like(T);mh=np.zeros_like(T);mk=np.zeros_like(T);pot=np.zeros_like(T)
    vec=np.zeros((len(T),2,2));phase=np.empty(len(T),dtype='U32');hdof=np.ones_like(T)
    running=np.zeros((len(T),3));Qarr=np.zeros_like(T);diagnostics=[];seed=None
    for i in range(len(T)-1,-1,-1):
        coords,res,info=ep.minimum(float(T[i]),seed);seed=coords
        v2=max(point.v**2+2*point.v*coords[0],0.);s2=max(point.vS**2+2*point.vS*coords[1],0.)
        phi=np.sqrt(v2);ss=np.sqrt(s2)
        # Invariant-to-canonical chain rule, including the boundary gradient.
        broken=phi>max(config.ew_vev_fraction_threshold*point.v,.02)
        if not broken:phi=0.
        J=np.array([phi/point.v,ss/point.vS])
        H=res.hess*np.outer(J,J)+np.diag(res.grad/np.array([point.v,point.vS]))
        vals,U=np.linalg.eigh(H)
        if np.min(vals)<-1e-5*max(point.mh**2,point.mK**2,T[i]**2):
            raise RuntimeError(f'Unstable thermal minimum at T={T[i]:g}: {vals}')
        R=U.T
        if abs(previous[0]@R[1])+abs(previous[1]@R[0])>abs(previous[0]@R[0])+abs(previous[1]@R[1]):
            R=R[::-1];vals=vals[::-1]
        for j in range(2):
            if previous[j]@R[j]<0:R[j]*=-1
        previous=R;v[i]=phi;s[i]=ss;mh[i],mk[i]=np.sqrt(np.maximum(vals,0));vec[i]=R;pot[i]=res.value
        broken=phi>max(config.ew_vev_fraction_threshold*point.v,.02)
        if not broken:v[i]=0.
        phase[i]='ew_broken_pq_broken' if broken else 'ew_symmetric_pq_broken';hdof[i]=1 if broken else 4
        Q,y=ep.running(T[i]);Qarr[i]=Q;running[i]=y[:3]
        diagnostics.append(dict(index=int(i),T_GeV=float(T[i]),**info))
    restored=s<=config.pq_vev_fraction_floor*point.vS
    if np.any(restored):raise RuntimeError('Loop comparator crosses PQ restoration; Goldstone transport not defined')
    cH,cS=thermal_coefficients(point.couplings(),config)
    flags=('portal_Landau_gauge_CW_finite_CT_RG_one_loop_thermal_Arnold_Espinosa',
           'portal_curvature_matching_not_full_pole_matching','portal_equilibrium_thermal_potential_comparator',
           'portal_real_tachyonic_continuation_and_explicit_Goldstone_IR_regulator',
           'portal_SM_gstar_background','portal_no_lattice_precision_crossover_claim')
    return PortalThermalHistory(T,v,s,phase,mh,mk,vec,hdof,pot,restored,cH,cS,flags,
        running_couplings=running,renormalization_scale=Qarr,
        background_audit=dict(revision=LOOP_REVISION,zero_temperature=ep.matching_audit(),nodes=diagnostics,
                              gauge='Landau',resummation='Arnold-Espinosa',potential='Vtree+VCW+VCT+VT+Vring'))
