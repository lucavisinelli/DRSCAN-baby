#!/usr/bin/env python3
"""Title-free PRL-style reduced figure; same limits as the full transport map."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext,FormatStrFormatter
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--boundaries',type=Path,help='Boundary JSON (default: boundaries.json in input directory; reference_rates uses bundled reference)' )
    p.add_argument('--no-contours',action='store_true',help='Omit the two black optical-depth lines, retaining light DeltaNeff iso-contours')
    args=p.parse_args(); OUT=args.out; OUT.mkdir(parents=True,exist_ok=True)
    files=sorted(args.input.glob('mass_*.npz'),key=lambda f:float(f.stem.split('_')[1]))
    if len(files)<2: raise SystemExit('Need at least two computed mass tables for map')
    with_data=[]
    for f in files:
        with np.load(f,allow_pickle=False) as a: with_data.append((float(a['mass']),a['theta'].copy(),a['values'].copy()))
    m=np.array([a[0] for a in with_data]); th=with_data[0][1]
    if not all(np.array_equal(a[1],th) for a in with_data): raise ValueError('inconsistent theta grid')
    vals=np.stack([a[2] for a in with_data]); z=vals[:,:,0].T
    if not np.all(np.isfinite(z)): raise ValueError('invalid map values')
    mg=np.linspace(m[0],m[-1],800); lg=np.linspace(np.log10(th[0]),np.log10(th[-1]),700)
    zz=PchipInterpolator(np.log10(th),PchipInterpolator(m,z,axis=1)(mg),axis=0)(lg)
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','pdf.fonttype':42})
    fig=plt.figure(figsize=(5.2,5.2)); ax=fig.add_axes([.12,.12,.72,.72]); ax.set_box_aspect(1)
    c=ax.pcolormesh(mg,10**lg,zz,shading='gouraud',cmap='viridis',vmin=0,vmax=.085,rasterized=True)
    levels=[v for v in [.02,.04,.06,.08] if np.min(zz)<v<np.max(zz)]
    if levels: ax.contour(mg,10**lg,zz,levels=levels,colors='#d3d3d3',linewidths=.6,alpha=.9)
    ax.set_yscale('log'); ax.set_xlim(30,100); ax.set_ylim(1e-8,1e-5); ax.set_xticks(np.arange(30,101,10)); ax.set_yticks(10.**np.arange(-8,-4)); ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_xlabel(r'$M_K\ \mathrm{[GeV]}$',fontsize=11); ax.set_ylabel(r'$\sin\theta$',fontsize=11)
    ax.tick_params(labelsize=9.5,direction='in',which='both',top=True,right=True,length=3)
    for s in ax.spines.values(): s.set_linewidth(.75)
    if not args.no_contours:
        path=args.boundaries or (ROOT/'reference_boundaries.json' if args.input.resolve()==(ROOT/'reference_rates').resolve() else args.input/'boundaries.json')
        if not path.is_file(): raise SystemExit('Missing boundary table: run compute_boundaries.py or explicitly supply --boundaries')
        rows=sorted(json.loads(path.read_text())['rows'],key=lambda r:r['M_K_GeV']); bm=np.array([r['M_K_GeV'] for r in rows]); xx=np.linspace(bm[0],bm[-1],800)
        for field,label,style,lw in [('sin_theta_tau_mix_1',r'$\tau_{\rm mix}=1$',(0,(.8,2)),1.0),('sin_theta_tau_late_1',r'$\tau_{\rm late}=1$',(0,(6,2,1,2)),1.15)]:
            yy=np.array([r[field] for r in rows]); assert np.all(np.isfinite(yy)) and np.all(yy>0)
            ax.plot(xx,np.exp(PchipInterpolator(bm,np.log(yy))(xx)),color='black',ls=style,lw=lw,label=label,zorder=8)
        ax.legend(loc='upper right',fontsize=6.5,frameon=True,fancybox=False,facecolor='white',framealpha=.93,edgecolor='.4',borderpad=.4,labelspacing=.3,handlelength=2.3)
        print('Optical-depth contours:',path)
    cax=fig.add_axes([.87,.12,.05,.72]); cb=fig.colorbar(c,cax=cax,ticks=np.arange(0,.081,.01)); cb.set_label(r'$\Delta N_{\rm eff}$',fontsize=11); cb.ax.tick_params(labelsize=9.2,direction='in'); cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f')); cb.outline.set_linewidth(.7)
    stem='Figure1_analytical_matched' if args.no_contours else 'Figure1_analytical_matched_two_contours'
    for ext in ('pdf','png'): fig.savefig(OUT/f'{stem}.{ext}',dpi=360,facecolor='white',bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
    with (OUT/'Figure1_reduced.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['M_K_GeV','sin_theta','DeltaNeff','Y_a_final','Y_K_final','nfev'])
        for i,mm in enumerate(m):
            for j,tt in enumerate(th): w.writerow([mm,tt,*vals[i,j]])
    print('Wrote',OUT/f'{stem}.pdf')
if __name__=='__main__': main()
