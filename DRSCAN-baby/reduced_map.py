#!/usr/bin/env python3
"""Reduced Maxwell-Boltzmann number and energy moments for the Higgs portal.

Natural units (GeV). Integration variable: ln(T_initial/T).
The first two state variables are yields divided by Y0; the third accumulates
Delta N_eff evaluated at the final photon temperature.
"""
import argparse,time,json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import kve
from scipy.interpolate import PchipInterpolator
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent

TH=np.geomspace(1e-8,1e-5,25)
MASS=np.arange(30.,100.1,10.)
Y0=.003  # Numerical yield normalization; initial yields are zero.
PREF=120/(7*np.pi**2)*(11/4)**(4/3)
def rates(m, dense=1):
 """Build the one-loop thermal history and MB rate table at reference mixing."""
 from thermal_backend.portal.model import PortalPoint
 from thermal_backend.portal.thermal import build_thermal_history,PortalThermalConfig
 from thermal_backend.portal.collision_basis import weak_curvature
 from thermal_backend.portal.damping import PortalMixingBath,HiggsDampingConfig,higgs_self_energy
 from thermal_backend.sm_backend import gstar_sm,hubble_radiation,analytic_cp_even_sm_widths
 def _inclusive_unit_sm_width(mass):
  if not np.isfinite(mass) or mass <= 0.: return 0.
  return float(sum(max(float(v),0.) for v in analytic_cp_even_sm_widths(float(mass),1.,1.,1.).values()))
 T=np.unique(np.r_[np.geomspace(1e4,m/45,55*dense),np.linspace(55,230,65*dense)])[::-1]
 h=build_thermal_history(T,PortalPoint(m,1e8,1e-7),PortalThermalConfig(background='one_loop'))
 mat=weak_curvature(h); mk=np.sqrt(mat[:,1,1]); assert np.all(mk>0)
 bath=PortalMixingBath(h,np.array([_inclusive_unit_sm_width(float(a)) for a in mk]),HiggsDampingConfig(mode='fractional_T',fractional_T=.05,turn_on_start_GeV=40.,turn_on_end_GeV=80.),collision_mass=mk)
 tt=np.unique(np.r_[np.geomspace(1e4,m/45,500*dense),np.linspace(55,230,701*dense),T])[::-1]
 x=np.log(1e4/tt); mm=np.interp(tt,T[::-1],mk[::-1]); vs=np.interp(tt,T[::-1],h.vS[::-1]); u=mm/tt
 r=.5*u*u*kve(2,u)*np.exp(-u); nk=tt**3/np.pi**2*r
 gv=np.array([bath.equilibrium_flux(float(t),'MB') for t in tt])/nk
 amp=[]
 for t in tt:
  gap,B,mnow,w,phase=bath.sample(float(t))
  if phase=='ew_broken_pq_broken':
   damp,_=higgs_self_energy(float(t),mnow,phase,bath.config,vacuum_rest_width=w,mass=mnow)
   amp.append(abs(B)/np.hypot(gap,mnow*float(damp))*100)
 ga=mm**3/(32*np.pi*vs**2)*kve(1,u)/kve(2,u)
 gr,gs=gstar_sm(tt); H=hubble_radiation(tt,gr); eps=1e-4; _,gp=gstar_sm(tt*np.exp(eps)); _,gm=gstar_sm(tt*np.exp(-eps)); jac=1+(np.log(gp)-np.log(gm))/(6*eps)
 _,gsf=gstar_sm(np.array([1e-5])); gsf=float(gsf[0]); ya=45/(2*np.pi**4*gs)/Y0; yk=ya*r
 W=PREF*(gsf/gs)**(4/3)*(2*np.pi**2/45*gs)*u/2*kve(2,u)/kve(1,u)*Y0
 return x,np.array([yk,ya,gv*jac/H,ga*jac/H,W]),max(amp),gsf

def solve(x,table,theta,rtol=2e-6):
 """Return Delta N_eff, final Goldstone/radial yields and RHS evaluation count."""
 x,table=np.asarray(x),np.asarray(table)
 if x.ndim!=1 or table.shape!=(5,x.size) or x.size<2 or not np.all(np.isfinite(x)) or not np.all(np.diff(x)>0) or not np.all(np.isfinite(table)) or np.any(table<0) or np.any(table[1]<=0):
  raise ValueError('Invalid rate table')
 if not np.isfinite(theta) or not 0<=theta<=1e-5 or not np.isfinite(rtol) or rtol<=0:
  raise ValueError('Invalid mixing or solver tolerance')
 interp=PchipInterpolator(x,table,axis=1); scale=(theta/1e-7)**2
 def rhs(t,y):
  k,a,v,g,w=interp(t); v*=scale
  # Signed conversion including inverse decays.
  conv=g*(y[0]-k*(y[1]/a)**2); dy=2*conv
  return [-v*(y[0]-k)-conv,dy,w*dy]
 def jac(t,y):
  k,a,v,g,w=interp(t); v*=scale; b=2*g*k*y[1]/a**2
  return [[-v-g,b,0],[2*g,-2*b,0],[2*w*g,-2*w*b,0]]
 s=solve_ivp(rhs,(x[0],x[-1]),[0.,0.,0.],method='LSODA',jac=jac,rtol=rtol,atol=[rtol*1e-3,rtol*1e-3,rtol*1e-4],max_step=.055)
 if not s.success or not np.all(np.isfinite(s.y[:,-1])): raise RuntimeError(s.message)
 return [float(s.y[2,-1]),float(s.y[1,-1]*Y0),float(s.y[0,-1]*Y0),int(s.nfev)]
def worker(task):
 m, mode, dense, rtol, out = task
 t=time.time()
 if mode == "cached":
  if dense != 1: raise ValueError("--dense is only supported with --mode fresh")
  with np.load(ROOT/f"reference_rates/mass_{m:g}.npz",allow_pickle=False) as data:
   x,a,amp,gsf=(data[k].copy() for k in ("x","rates","amp","gsf"))
 else:
  x,a,amp,gsf=rates(m,dense=dense)
 vals=np.array([solve(x,a,th,rtol=rtol) for th in TH])
 np.savez(Path(out)/f"mass_{m:g}.npz",mass=m,theta=TH,values=vals,x=x,rates=a,amp=amp,gsf=gsf)
 print(m,'peak',vals[:,0].max(),TH[vals[:,0].argmax()], 'bench',vals[[0,8,16,24],0], 'sec',time.time()-t,flush=True)
 return m

def main():
 p=argparse.ArgumentParser(description="Standalone reduced Figure 1; fresh regenerates microscopic rates, cached only reuses archived rate arrays.")
 p.add_argument('--mode',choices=['fresh','cached'],default='fresh')
 p.add_argument('--workers',type=int,default=4)
 p.add_argument('--masses',type=float,nargs='+',default=list(MASS))
 p.add_argument('--dense',type=int,default=1)
 p.add_argument('--rtol',type=float,default=2e-6)
 p.add_argument('--out',type=Path,default=ROOT/'results')
 args=p.parse_args()
 if args.workers<1 or args.dense<1 or not np.isfinite(args.rtol) or args.rtol<=0: p.error('invalid numerical controls')
 if not all(np.isfinite(m) and 30<=m<=100 for m in args.masses) or len(set(args.masses))!=len(args.masses): p.error('Choose distinct masses in 30--100 GeV')
 if args.mode=='cached' and (args.dense!=1 or not all(m in MASS for m in args.masses)): p.error('Cached mode requires archived masses and dense=1')
 args.out.mkdir(parents=True,exist_ok=True)
 if list(args.out.glob('mass_*.npz')): p.error('Output already contains mass tables; choose a new --out directory')
 tasks=[(m,args.mode,args.dense,args.rtol,str(args.out.resolve())) for m in args.masses]
 if args.workers==1:
  for task in tasks: worker(task)
 else:
  with ProcessPoolExecutor(max_workers=args.workers) as ex: list(ex.map(worker,tasks))

 (args.out/'run_config.json').write_text(json.dumps(dict(mode=args.mode,masses_GeV=args.masses,sin_theta=TH.tolist(),dense=args.dense,rtol=args.rtol,vS_GeV=1e8,reference_sin_theta=1e-7,c_h=.05,damping_window_GeV=[40,80]),indent=2)+'\n')

if __name__=='__main__':
 main()
