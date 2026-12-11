"""Auditable external timelike retarded Higgs input; no SM table is invented."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator

SCHEMA = "pqscan_higgs_retarded_timelike_v1"
CONVENTION = "delta_Re_Pi=Re_Pi_R-Re_Pi_static; Im_Pi_R=-E*Gamma_net"


class RetardedSelfEnergy:
    def __init__(self,path):
        p=Path(path);self.sha256=hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(p,allow_pickle=False) as data:
            if str(data['schema'].item())!=SCHEMA:raise ValueError('unsupported Higgs self-energy schema')
            self.provenance=json.loads(str(data['provenance_json'].item()))
            if self.provenance.get('convention')!=CONVENTION:
                raise ValueError('self-energy must subtract the real static correction already in the Hessian')
            if self.provenance.get('phase_scope')!='ew_broken_pq_broken':
                raise ValueError('self-energy input must specify broken-phase scope')
            for key in ('source','gauge','method','uncertainty'):
                if not isinstance(self.provenance.get(key),str) or not self.provenance[key].strip():
                    raise ValueError('self-energy input lacks provenance: '+key)
            self.axes=tuple(np.array(data[key],float,copy=True) for key in ('T_GeV','p_over_T','invariant_mass_over_T'))
            gamma=np.array(data['gamma_net_GeV'],float,copy=True)
            delta=np.array(data['delta_Re_Pi_GeV2'],float,copy=True)
        for i,axis in enumerate(self.axes):
            if axis.ndim!=1 or len(axis)<2 or np.any(~np.isfinite(axis)) or np.any(np.diff(axis)<=0):
                raise ValueError('self-energy axes must be finite, ascending and have at least two nodes')
            if np.any(axis<0) or (i!=1 and np.any(axis<=0)):raise ValueError('invalid self-energy axis')
        expected=tuple(map(len,self.axes))
        if gamma.shape!=expected or delta.shape!=expected:raise ValueError('self-energy arrays must align with (T,p/T,sqrt(k^2)/T)')
        if np.any(~np.isfinite(gamma)) or np.any(gamma<0) or np.any(~np.isfinite(delta)):
            raise ValueError('self-energy must be finite with nonnegative net damping')
        axes=(np.log(self.axes[0]),self.axes[1],np.log(self.axes[2]))
        self._gamma=RegularGridInterpolator(axes,gamma,bounds_error=True)
        self._delta=RegularGridInterpolator(axes,delta,bounds_error=True)

    def sample(self,T,E,invariant_mass):
        E=np.asarray(E,float);m=float(invariant_mass)
        if not np.isfinite(T) or T<=0 or not np.isfinite(m) or m<=0 or np.any(~np.isfinite(E)):
            raise ValueError('self-energy sample requires finite positive T and invariant mass')
        if np.any(E<m*(1-1e-12)):raise ValueError('self-energy energy must be on a timelike shell')
        momentum=np.sqrt(np.maximum(E*E-m*m,0))
        x=np.column_stack((np.full(E.size,np.log(T)),momentum.reshape(-1)/T,np.full(E.size,np.log(m/T))))
        try:return self._gamma(x).reshape(E.shape),self._delta(x).reshape(E.shape)
        except ValueError as exc:raise ValueError('Higgs self-energy query outside supplied domain; extrapolation forbidden') from exc

    def metadata(self):
        return dict(schema=SCHEMA,sha256=self.sha256,provenance=self.provenance,
            domain={key:[float(a[0]),float(a[-1])] for key,a in zip(('T_GeV','p_over_T','invariant_mass_over_T'),self.axes)},
            interpolation='linear in log(T), p/T, log(sqrt(k^2)/T)',total_net_damping=True,
            added_to_fractional_T=False,extrapolation=False,static_real_part_subtracted=True,
            automatic_causality_or_SM_precision_certificate=False,
            scope='mixing and inclusive aa/bath timelike operators; scalar tree cuts remain a separate closure')


@lru_cache(maxsize=8)
def _load(path,digest):
    result=RetardedSelfEnergy(path)
    if result.sha256!=digest:raise ValueError('self-energy input changed during loading')
    return result


@lru_cache(maxsize=8)
def _from_signature(path,size,mtime_ns):
    return _load(path,hashlib.sha256(Path(path).read_bytes()).hexdigest())


def load_self_energy(path):
    p=Path(path).resolve();s=p.stat()
    return _from_signature(str(p),s.st_size,s.st_mtime_ns)
