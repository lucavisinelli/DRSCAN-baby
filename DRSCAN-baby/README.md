# DRSCAN-baby

**Reduced Boltzmann transport for radial and Goldstone dark radiation**

Proposed release v0.1.0 — companion to *Dark Radiation from a Dynamical Radial Mode* (Miriam Bulliri and Luca Visinelli).

![Reduced dark radiation map](reference_figure/Figure1_analytical_matched_two_contours.png)

This package computes the reduced number-plus-energy moment model for the SM + complex singlet portal. No external transport-code checkout, outputs, rate tables, data downloads, or momentum-dependent solver are needed in fresh mode. The local thermal backend is extracted from PQSCAN-lite 0.35.5b4, not an independently derived implementation of its microscopic physics. Only the fractional-T damping / one-loop thermal path used for this figure is validated. The unused transport-boundary method was removed from the damping module. The SM EOS and inclusive scalar width functions and their dependencies are extracted from `_static_impl.py`; the inclusive-width wrapper uses the same positive-channel sum as `portal/rates.py`. The thermal model, radiative potential, weak curvature and damping routines otherwise retain their original numerical prescriptions.

DRSCAN-baby is the reduced-moment companion to DRSCAN, not the full momentum-dependent solver.

## Quick start

Reference environment: Python 3.13.5. Python 3.10+ with compatible dependencies is intended, but only the reference environment has been checked for this release.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reference.txt
python -m unittest discover -s tests -v
WORKERS=4 bash run_figure1.sh cached results_cached
python verify_reference.py results_cached
```

Cached mode solves the ODEs from the bundled thermal tables. It does not merely redraw stored numerical results.

## Fresh calculation (without archived rate tables)

```sh
WORKERS=4 bash run_figure1.sh fresh results_fresh
```

On macOS, use `WORKERS=4 caffeinate -is bash run_figure1.sh fresh results_fresh` to prevent sleep. The script regenerates the 200-point map and both 29-point optical-depth contours using the bundled thermal backend. It writes the following into the chosen output directory (`results_fresh/` above):

- `Figure1_analytical_matched_two_contours.pdf` and `.png`: the latest title-free figure, with the two black optical-depth lines.
- `Figure1_analytical_matched.pdf` and `.png`: the same figure without the optical-depth lines.
- `Figure1_reduced.csv`, `mass_*.npz`, `boundaries.json`: numerical results and contour tables.

Run individual steps with `python3 -u reduced_map.py --mode fresh --workers 4`, `python3 -u compute_boundaries.py --workers 4`, and `python3 plot_reduced.py` (add `--no-contours` for the plain figure). Fresh mode never reads the archived reference rate or boundary tables. Cached mode (`WORKERS=4 bash run_figure1.sh cached results_cached`) solves the yield equations using the bundled rate arrays and uses the archived boundaries. For plotting the already bundled 200 numerical points without solving the equations again, run `python3 plot_reduced.py --input reference_rates --out results_preview --boundaries reference_boundaries.json`. The plotting command requires the input directory's `boundaries.json` (except for a preview of `reference_rates/`) or an explicitly supplied boundary file. This prevents accidental reuse of archived contours with a newly computed map. Choose a new output directory for each run; the solver rejects pre-existing mass tables. A higher resolution fresh map can be calculated using `python3 -u reduced_map.py --mode fresh --workers 4 --dense 2 --rtol 2e-8 --out results_dense`.

## Physics and numerics

- Eight masses from 30 to 100 GeV; 25 log-spaced sin(theta) values from 1e-8 to 1e-5; vS=1e8 GeV. Thermal histories calculated at sin(theta_ref)=1e-7, and the relaxation rate scaled as sin(theta)^2. Higgs damping c_h=0.05, smoothstep from 40 to 80 GeV. Mixing only when both the EW and global U(1) symmetries are broken.
- One-loop Landau gauge curvature background, weak radial shell, thermal singlet VEV; Gamma_a=M_K(T)^3/(32*pi*vS(T)^2). MB average of the time-dilation factor K1/K2 and of the momentum-dependent mixing kernel. SM EOS from Saikawa and Shirai (JCAP 05 (2018) 035, arXiv:1803.01038).
- Radiation-dominated SM Hubble rate, adiabatic visible expansion, initially vanishing radial/Goldstone yields at T=1e4 GeV. Integrate in ln(T_i/T) to T=M_K(vacuum)/45, then freely redshift to T_f=1e-5 GeV. No fitted parameters, no quasistatic approximation in the numerical evolution. LSODA (analytic Jacobian, relative tolerance 2e-6); independent signed Goldstone energy moment, not rho_a=3 T n_a.
- Only mixing relaxation and K<->aa are included. The common-temperature MB closure is not a self-consistent full spectral solution. Differences from full transport are physical-model discrepancies, not resolved by the standalone extraction.
- Plotting uses shape-preserving interpolation for display; square panel, no title or mesh markers, viridis color scale 0–0.085, mass axis 30–100 GeV and mixing axis 1e-8–1e-5. Only the two optical-depth curves are featured; light radiation iso-contours remain. No vertical Higgs threshold marker.
- Early contour: narrow-crossing optical depth at p*=3T*, using the original 65 EW and 55 logarithmic thermal nodes, with cooling approximation dT/dt=-HT. Late contour: integrate the linearized effective chemical relaxation rate from vacuum M_K/T=3 to 35, including the SM entropy Jacobian. Both are rate-only diagnostics, calculated at the reference mixing and scaled quadratically; neither is a strict enhancement boundary or a fit to the map.

## Validation and provenance

`validation.json` records a full 200-point fresh rerun and a 200-point cached rerun against the archived reduced results. In the tested environment (versions recorded there), rate arrays, temperature grids, and all stored result entries were exactly identical. Cross-platform floating point identity is not promised. The optional `reference_rates/` directory contains the archived reference rate and result arrays and the prior convergence test. It is not required in fresh mode. `reference_figure/` contains the original numerical CSV and the updated matched-style figures. The archived contour regression is recorded in `boundary_validation.json`. No full momentum-dependent scan output is bundled or used.

The standalone extraction reuses the parent project's thermal prescriptions; it verifies software independence of the reduced solver, not independence of the shared physical inputs. Cite the original public thermal backend and relevant physical references in scientific work.


### Release checks (2026-12-10)

- Fresh thermal-rate generation at 40 GeV and all 25 mixing points: exact equality with archived grid, rates and stored solution values.
- Cached integration across all eight masses and 200 points: exact equality of all stored solution values.
- Two unit tests passed (including zero-mixing initial vacuum and malformed grid checks).
- Both map styles regenerated using the new plotting script and archived optical depths.
- A new all-mass contour calculation was attempted but reached the execution limit before completion. The earlier 29-mass contour validation is retained as historical evidence, not a new release test.

Machine-readable checks are in `provenance/release_cached.json` and `provenance/release_fresh_M40.json`. The cached check's contour comparison checks the copied archive, not fresh contour generation. `verify_reference.py` checks the computed physical endpoints at a default relative tolerance of 0.3% with an absolute tolerance of 1e-12; this is a software regression threshold, not a bound on physical accuracy. GitHub Actions configuration is included but has not been run on GitHub.

### DRSCAN-baby rename checks (2026-12-11)

Both unit tests passed and the cached calculation reproduced all 200 archived solution entries exactly (including the stored endpoint diagnostics). Both figure styles regenerated. The machine-readable comparison is in `provenance/drscan_baby_rename_cached.json`; its contour comparison uses archived boundaries, not freshly calculated contours. No new fresh thermal or contour calculation was performed for the rename. The numerical equations and thermal backend algorithms are unchanged.

## Equations and scope

Let Y_K and Y_a be visible-entropy-normalized abundances, z_a = Y_a/Y_a^eq, and D = Y_K - z_a^2 Y_K^eq. In natural units the solver evolves

```
dY_K/dt = -gamma_mix_bar (Y_K - Y_K^eq) - Gamma_a_bar D
dY_a/dt = 2 Gamma_a_bar D
Q_a     = M_K(T) Gamma_a(T) s_vis D
```

The energy source is signed and is integrated with radiation redshift. The code uses Maxwell–Boltzmann moments and a fixed visible bath; the full momentum-dependent calculation (DRSCAN) additionally evolves distributions, backreaction and other collision terms. The reduced map is not the full momentum-dependent main-text Figure 1 and must not be used to claim identical physical predictions. The late optical-depth integral terminates at x=35 rather than infinity; the endpoint is a numerical truncation. The thermal backend is shared with the parent project; this is not an independent microscopic cross-check.

## Citation and licensing

Parent software: [PQSCAN-lite v0.35.5b4](https://doi.org/10.5281/zenodo.23295296). The `thermal_backend/` directory was adapted in the original standalone extraction, with import/dependency changes documented above. Its original attribution and CC BY 4.0 notice are preserved in `provenance/`. Source archive hashes are recorded in `provenance/source_archives.json`.

Proposed citation metadata for the new release is in `CITATION.cff`. Confirm author attribution and the license for newly authored material before making the repository public. No new DOI is assigned here. Cite the associated paper and the parent software as appropriate. For the EOS, cite Saikawa and Shirai, JCAP 05 (2018) 035, arXiv:1803.01038. See the paper for the remaining thermal and collision-model references.
