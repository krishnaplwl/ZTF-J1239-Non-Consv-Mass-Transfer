# ZTF J1239+8347: non-conservative mass transfer in a brown-dwarf binary

Code, MESA run data, figures, tables for
*"Can Non-Conservative Mass Transfer Stabilise the Brown-Dwarf Binary ZTF J1239+8347?"* (K. Paliwal).

## Summary

ZTF J1239+8347 is the first known mass-transferring brown-dwarf binary, with an orbital period of 57.41 min, an 8904 K accretion hotspot, and component masses initially estimated at 60–80 M<sub>Jup</sub>. Along a 1 Gyr isochrone, conservative mass transfer is dynamically unstable because partially degenerate donors expand on mass loss (ζ<sub>s</sub> ≡ d ln R<sub>d</sub> / d ln M<sub>d</sub> < 0). We test whether system age and non-conservative mass loss resolve this tension using a nine-age grid of 266 MESA substellar models (t<sub>0</sub> = 0.1–10 Gyr, M<sub>0</sub> = 20–80 M<sub>Jup</sub>, |Ṁ| = 10<sup>-9</sup>–10<sup>-4</sup> M<sub>Jup</sub> yr<sup>-1</sup>), combining control-subtracted exponents ζ<sub>s</sub> with Roche-lobe exponents for isotropic and zero-angular-momentum-floor ejection, quasi-steady transfer rates, and integrated ballistic-stream energetics.

We find that dynamical stability and Roche-lobe contact depend on age. Matching the 57.41 min lobe at 2–5 Gyr selects M<sub>d</sub> ≃ 50–56 M<sub>Jup</sub> with M<sub>a</sub> ≃ 70–80 M<sub>Jup</sub>, whereas 60/80 M<sub>Jup</sub> (q = 0.75) is marginal at best and excluded when the donor's potential is included. The most plausible stable configuration in our grid is an older (≥ 2 Gyr) system with M<sub>a</sub> ≃ 70 M<sub>Jup</sub> and M<sub>d</sub> ≃ 50 M<sub>Jup</sub>.

## Layout

| Path | Contents |
|------|----------|
| `ztf_j1239_simulations.py` | Main inlist creation and code for MESA|
| `ztf_j1239_figures.py` | The six figures |
| `make_tables.py` | Every table of the paper |
| `tools/` | `secular_survival_check.py`, `regen_fallback_tables.py` |
| `runs/` | 266 MESA run directories |
| `models/` | 175 MESA `.mod` start models |
| `out/` | Cached reductions of the runs (`age_grid_curves.json`, `rate_ladder.json`, `zeta_model.json`, `zeta_variants.json`, `cond_compare.json`) |
| `data/COND03_1Gyr.csv` | Baraffe et al. (2003) COND03 1 Gyr benchmark |
| `results/` | Stored outputs: simulation JSON, tables JSON, secular-survival log |
| `figures/` | Figures 1–6 as generated |
| `tests/` | `pytest` suite |

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh            # ~15 min on 2 cores: simulations, figures, tables, lifetime check, tests, PDF
# or step by step
python3 ztf_j1239_simulations.py --strict --out results/ztf_j1239_simulation_results.json
python3 ztf_j1239_figures.py --strict --outdir figures
python3 make_tables.py            # add --skip-qmax to skip the slow q_max scan 
pytest -q tests
```

`--strict` makes the code fail if `runs/` is missing instead of silently falling back to embedded tables
(the fallback values are kept in the code only so that the module imports standalone, and a warning is printed when used).
Provenance (how many run histories vs. cached JSON were used) is written to the `provenance` field of the results JSON.

Regenerating the MESA runs themselves needs MESA r25.12.1: `python3 ztf_j1239_simulations.py --mode mesa-gen --mesa-runs <dir>` writes the inlists.
