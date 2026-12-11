#!/usr/bin/env python3
"""Recompute both reference rate-only contours with the local thermal backend.
The early contour retains the archived narrow-crossing convention p*=3T*,
|dDelta/dt|=HT*|dDelta/dT|. The late contour uses the SM entropy Jacobian.
No external transport-code installation, scan results or cached rates are required.
"""
from pathlib import Path
import argparse,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import simpson
from scipy.special import kve
from thermal_backend.portal.model import PortalPoint
from thermal_backend.portal.thermal import build_thermal_history,PortalThermalConfig
from thermal_backend.portal.collision_basis import weak_curvature
from thermal_backend.portal.damping import HiggsDampingConfig,PortalMixingBath
from thermal_backend.sm_backend import gstar_sm,hubble_radiation,analytic_cp_even_sm_widths
ROOT=Path(__file__).resolve().parent
REF=1e-7

def H(T):
    gr,_=gstar_sm(np.asarray(T,float))
    return hubble_radiation(np.asarray(T,float),gr)

def one_mass(mass):
    point=PortalPoint(mass,1e8,REF)
    cfg=PortalThermalConfig(background='one_loop')
    T=np.unique(np.r_[np.geomspace(1e4,1e-2,55),np.linspace(55,230,65)])[::-1]
    h=build_thermal_history(T,point,cfg); mat=weak_curvature(h)
    gap=mat[:,0,0]-mat[:,1,1]; B=mat[:,0,1]; mk=np.sqrt(np.maximum(mat[:,1,1],0))
    mask=(T>=70)&(T<=230)&(np.asarray(h.phase)=='ew_broken_pq_broken')
    inds=np.flatnonzero((gap[:-1]*gap[1:]<=0)&mask[:-1]&mask[1:])
    if len(inds)!=1: raise ValueError(f'{mass}: expected one crossing')
    k=inds[0]; slope=(gap[k+1]-gap[k])/(T[k+1]-T[k]); tc=T[k]-gap[k]/slope
    bc=np.interp(tc,T[::-1],B[::-1]); mc=np.interp(tc,T[::-1],mk[::-1]); ec=np.hypot(mc,3*tc)
    tau_mix=float(np.pi*bc**2/(ec*abs(slope)*float(H([tc])[0])*tc))
    # Native late-contour grid: separate, not the coarse yield-solver table.
    T=mass/np.geomspace(3,35,65); h=build_thermal_history(T,point,cfg)
    mk=np.sqrt(weak_curvature(h)[:,1,1]); assert np.all(mk>0) and np.all(np.asarray(h.phase)=='ew_broken_pq_broken')
    widths=np.array([sum(max(float(v),0.) for v in analytic_cp_even_sm_widths(float(m),1.,1.,1.).values()) for m in mk])
    bath=PortalMixingBath(h,widths,HiggsDampingConfig(mode='fractional_T',fractional_T=.05,turn_on_start_GeV=40.,turn_on_end_GeV=80.),collision_mass=mk)
    x=np.geomspace(3,35,241); t=mass/x; u=np.interp(t,T[::-1],mk[::-1])/t
    r=.5*u*u*kve(2,u)*np.exp(-u); nk=t**3/np.pi**2*r
    gv=np.array([bath.equilibrium_flux(float(temp),'MB') for temp in t])/nk
    eps=1e-4; _,gp=gstar_sm(t*np.exp(eps)); _,gm=gstar_sm(t*np.exp(-eps)); J=1+(np.log(gp)-np.log(gm))/(6*eps)
    tau_late=float(simpson(gv*(4*r)/(1+4*r)*J/H(t),x=np.log(x)))
    assert np.isfinite(tau_mix) and tau_mix>0 and np.isfinite(tau_late) and tau_late>0
    row=dict(M_K_GeV=float(mass),sin_theta_tau_mix_1=REF/np.sqrt(tau_mix),sin_theta_tau_late_1=REF/np.sqrt(tau_late),tau_mix_reference=tau_mix,tau_late_reference=tau_late)
    print(f'{mass:g} GeV: tau_mix=1 at {row["sin_theta_tau_mix_1"]:.7g}; tau_late=1 at {row["sin_theta_tau_late_1"]:.7g}',flush=True)
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--workers',type=int,default=4); p.add_argument('--out',type=Path,default=ROOT/'results'/'boundaries.json'); args=p.parse_args()
    if args.workers<1: p.error('workers must be positive')
    masses=np.linspace(30,100,29)
    if args.workers==1: rows=list(map(one_mass,masses))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool: rows=list(pool.map(one_mass,masses))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(vS_GeV=1e8,theta_reference=REF,x_start=3,x_stop=35,rows=rows),indent=2)+'\n')
if __name__=='__main__': main()
