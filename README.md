# QUEEN-BEE  
**Q-U Event-by-Event Nested sampling for Bayesian EVPA Evolution** 

Version: `4.0` (development branch)  
Authors: Swati Ravi, Mason Ng, Herman Marshall, James Steiner  

---

## Overview  
QUEEN-BEE is a Bayesian framework for analyzing X-ray polarization data, with a particular focus on Imaging X-ray Polarimetry Explorer (IXPE) observations. It implements **nested sampling** (via [`bilby`](https://git.ligo.org/lscsoft/bilby)) to infer polarization properties directly from event data in **Stokes (q,u)** space, accounting for variations in polarization degree (PD) and electric vector position angle (EVPA).

QUEEN-BEE is intended for scientific use only and comes with **ABSOLUTELY NO WARRANTY**.

### IMPORTANT UPDATES IN VERSIONS 3.3 AND LATER

Version 3.3 corrects a factor-of-two error in the log-likelihood supplied to the Bayesian sampler. Previous versions returned the negative of the polarization statistic (S = −2 ln L), rather than converting it to the log-likelihood (ln L = −S/2). This correction alone leaves maximum-likelihood estimates unchanged but affects posterior distributions, credible intervals, Bayesian evidences, and Bayes factors.

Version 4.0 additionally introduces:

- Corrected source-count optimization using the derivative of the event-level log-likelihood, including the nonnegative source-count boundary.
- An analytical unpolarized reference model and normalized polarization priors, including optional radio-informed EVPA priors.
- Time- and energy-dependent EVPA and PD models, with numerically safeguarded likelihoods.
- General phase-resolved analysis using user-defined phase bins.
- Command-line data configuration, standardized posterior summaries, and versioned output directories.
- Track-dependent modulation factors calibrated to the official IXPE curves, now used by default (`--mu-model calibrated`). The `bg_flag` event cut is no longer applied by default.

The source-count normalization is profiled, not marginalized; the evidence is evaluated using this profile likelihood and the specified polarization priors. Users should rerun analyses performed with affected versions using fresh output directories. Previously calculated evidences cannot generally be corrected by dividing them by two.

**Version 4.0 is currently a development version ONLY.** 

---

## Features and Function Specifications

| Model (CLI) | Python runner | Description |
| --- | --- | --- |
| `unpolarized` | `scout_unpolar` | Null hypothesis, q = u = 0; analytical log-evidence |
| `constant` | `scout_const` | Constant PD and EVPA |
| `rotating` | `scout_rot` | Constant PD, linear EVPA evolution in time |
| `constant-prior` | `scout_polar_prior` | Constant polarization with optional informative EVPA prior |
| `rotating-prior` | `scout_polar_prior` | Linear EVPA evolution in time with optional informative EVPA prior |
| `energy-rotating` | `scout_energy_rot` | Constant PD, linear EVPA evolution in energy |
| `pd-energy` | `scout_energy_evol` | Linear PD evolution in energy, constant EVPA |
| `pd-time` | `scout_evol` | Linear PD evolution in time, constant EVPA |

Polarized models return posterior samples, median values, 90% credible intervals, and log-evidence with sampling uncertainty. The original runner names are retained; `scout_pd_energy` is an alias for `scout_energy_evol`.

---

## Installation  

To test the version 4.0 development branch, clone the repository and install dependencies:

```bash
git clone -b v4.0-dev https://github.com/swati-ravi/QUEEN-BEE
cd QUEEN-BEE
pip install -r requirements.txt
pip install ixpeobssim   # provides the calibration files
```

For an existing clone:

```bash
git fetch origin
git checkout v4.0-dev
git pull --ff-only
```

## Requirements

Dependencies are listed in `requirements.txt`. Core packages include:
- Python 3.10+ 
- `numpy`
- `scipy`
- `astropy`
- `pandas`
- `matplotlib`
- `bilby`
- `dynesty`
- `corner`
- `mpmath`

---

## Quick start

1. Find the source centroid in **physical** pixel coordinates, for example with a circle region and *Region > Centroid* in SAOImage DS9.
2. Run the unpolarized and constant models, replacing the paths, centroid and calibration date with your own:

```bash
python3 queen-bee.py unpolarized --source my_source \
    --eventdir "/path/to/event_l2/ixpe01234567_det{0}_evt2_v01.fits" \
    --x-center 300 --y-center 300 --modfact 20240701

python3 queen-bee.py constant --source my_source \
    --eventdir "/path/to/event_l2/ixpe01234567_det{0}_evt2_v01.fits" \
    --x-center 300 --y-center 300 --modfact 20240701
```

The difference between the two log-evidences is the log Bayes factor for polarization. Run time grows with the number of events: large data sets can take many hours per model.

### Several models or sources

`run_suite.sh` runs a set of models on one source, and `run_all.sh` does this for every line of a list file (see `sources_example.txt`). Extra `queen-bee.py` options can be added at the end of a line.

```bash
cp sources_example.txt my_sources.txt      # then edit it
./run_all.sh my_sources.txt                # one source at a time
./run_all.sh my_sources.txt 3              # three sources at once
python3 summarize_suite.py                 # table of Bayes factors and parameters
```

Options are set as environment variables:

```bash
MODELS="unpolarized constant pd-energy" NLIVE=250 ./run_all.sh my_sources.txt
```

| Variable | Description | Default |
| --- | --- | --- |
| `MODELS` | Models to run | unpolarized, constant, rotating, energy-rotating, pd-energy, pd-time |
| `NLIVE` | Live points | 500 |
| `CUTS` | `nocut`, `bgcut` or both; `bgcut` applies the `bg_flag` event cut with `--mu-model curve` | nocut |

Text output is saved in `logs/`. Finished models are skipped if the command is repeated. Do not start two runs of the same source and model at the same time.

---

## Data Input  

QUEEN-BEE requires:
- **IXPE level-2 event files** for DU1, DU2, and DU3.
- **Modulation factor file** (FITS format).
- Source and background region definitions (arcsec).
- Source centroid (physical pixel coordinates).
- Optionally, background-rejected event files for faint sources.

Modulation-factor files are read from the installed `ixpeobssim` package. If `ixpeobssim` is not installed, or to use other files, give their location with `--modfact-dir /path/to/caldb/ixpe/gpd/cpf/modfact`.

All other data configuration is provided through the command line:

| Argument | Description | Default |
| --- | --- | --- |
| `--modfact` | Calibration date (YYYYMMDD), FITS filename, or absolute path | Required |
| `--modfact-dir` | Directory of the calibration files | Installed `ixpeobssim` |
| `--eventdir` | Event-file path template, with `{0}` replaced by the DU number (1–3) | Required |
| `--source` | Source or analysis label used in output directory names | Required |
| `--emin` | Minimum energy (keV) | 2.0 |
| `--emax` | Maximum energy (keV) | 8.0 |
| `--x-center` | Source centroid X (physical pixels) | 300 |
| `--y-center` | Source centroid Y (physical pixels) | 300 |
| `--reg` | Source extraction radius (arcsec) | 60 |
| `--r-innerbg` | Inner background radius (arcsec) | 150 |
| `--r-outerbg` | Outer background radius (arcsec) | 300 |
| `--mu-model` | Modulation factors: `calibrated`, `curve` or `event` (see below) | calibrated |
| `--bg-flag` | Apply the `bg_flag` event cut; requires `curve` or `event` | no cut |

For example, `--modfact 20240101` resolves to `ixpe_d1_obssim20240101_mfact_v013.fits` in the configured directory. Specify the appropriate calibration date for the observation; it is not inferred from the event files. A full filename or absolute path can be supplied instead. The loader substitutes the matching DU1-DU3 files, and the `alpha075` versions for the weighted diagnostics, from the same directory.

Available calibration dates include 20211209, 20220702, 20230101, 20230702, 20240101, 20240701, 20250101, 20250701, 20260101 and 20260701, depending on the installed `ixpeobssim` version. Use the latest date on or before the observation.

### Modulation factors

| `--mu-model` | Modulation factor of each event |
| --- | --- |
| `calibrated` | **Default.** Depends on energy and track weight (`W_MOM`), scaled at each energy to reproduce both the official unweighted and `alpha075` weighted calibration curves. Requires `W_MOM` values and at least 500 source events per detector (and per phase bin). |
| `curve` | Official unweighted calibration curve at the event energy. Slightly larger uncertainties. |
| `event` | Original event-level track formula. It is not normalized to the official curves, so PD can be offset. |

With `calibrated`, the log reports `beta` for each detector (1 means that modulation is proportional to track weight) and the percentage of events whose factor was limited to 0-1. Values of `beta` far from 1, or more than about 1% of events limited, suggest checking the data or using `curve`.

For faint sources the energy steps are coarser. In simulations with 1,000 source events per detector, PD was about 5% low (relative), well below the statistical uncertainty; with 10,000 it was 1-2% low.

The official curves describe events without the `bg_flag` cut. Before this update, `event` with the cut was the default; use `--mu-model event --bg-flag` to reproduce those runs.

---

## Usage  

### Command-line usage  

```bash
python3 queen-bee.py MODEL [data arguments] [model options]
```

For example:

```bash
python3 queen-bee.py constant \
    --modfact 20240101 \
    --eventdir "/path/to/event_l2/ixpe03003401_det{0}_evt2_v01_rej_3.fits" \
    --source gx_13p1 \
    --x-center 288.37227 --y-center 301.97537
```

Use extraction regions and calibration appropriate for your observation. To run multiple models on the same dataset, the data arguments can be defined once in a Bash or Zsh terminal:

```bash
DATA_ARGS=(
    --modfact 20240101
    --eventdir "/path/to/event_l2/ixpe03003401_det{0}_evt2_v01_rej_3.fits"
    --source gx_13p1
    --x-center 288.37227 --y-center 301.97537
)

python3 queen-bee.py unpolarized "${DATA_ARGS[@]}"
python3 queen-bee.py constant "${DATA_ARGS[@]}"
python3 queen-bee.py rotating "${DATA_ARGS[@]}"
python3 queen-bee.py energy-rotating "${DATA_ARGS[@]}"
python3 queen-bee.py pd-energy "${DATA_ARGS[@]}"
python3 queen-bee.py pd-time "${DATA_ARGS[@]}"
```

### Radio-informed EVPA priors

The agnostic polarization prior is uniform over the physical Stokes disk. The prior-based models sample squared PD and EVPA, allowing a normalized external EVPA prior without changing the event-level likelihood. Supply both the center and width in degrees to specify an informative prior, for example:

```bash
python3 queen-bee.py constant-prior "${DATA_ARGS[@]}" --evpa-center 27 --evpa-sigma 5
python3 queen-bee.py constant-prior "${DATA_ARGS[@]}" --evpa-center 117 --evpa-sigma 5
python3 queen-bee.py rotating-prior "${DATA_ARGS[@]}" --evpa-center 27 --evpa-sigma 5
python3 queen-bee.py constant-prior "${DATA_ARGS[@]}"
```

EVPA is axial (modulo 180 degrees). For a radio jet at 27 degrees, the first two examples represent parallel and perpendicular priors. Omit both options for an agnostic EVPA prior. These options are also supported by `pd-energy` and `pd-time`.

For evolving models, Stokes parameters refer to the reference time or energy. PD-evolution priors are restricted to physically allowed PD (0–1) over the modeled interval.

### Safemode

```bash
python3 queen-bee.py energy-rotating "${DATA_ARGS[@]}" --safemode
```

All polarized models support `--safemode`, which adds numerical safeguards and parameter checks without changing the intended likelihood. 

### Phase-resolved analysis

The input event files must already contain a `PHASE` column with phases between 0 and 1. QUEEN-BEE does not calculate phases or perform barycentric correction.

```bash
python3 queen-bee.py constant "${DATA_ARGS[@]}" --phase-bins 10
python3 queen-bee.py constant "${DATA_ARGS[@]}" --phase-edges 0 0.2 0.5 0.8 1
```

These options can be used with any model. Source and background events are selected separately in each phase bin, and bins without source-region events are skipped.

### Additional options

| Argument | Description |
| --- | --- |
| `--evpa-center`, `--evpa-sigma` | Informative EVPA prior center and width (degrees) |
| `--rotrate-max` | Maximum absolute EVPA slope in time (default: 200 degrees/day) |
| `--energy-rotrate-max` | Maximum absolute EVPA slope in energy (default: 200 degrees/keV) |
| `--pd-rate-max` | Maximum absolute PD slope in energy (polarization fraction/keV; default: limited only by 0 <= PD <= 1 across the band) |
| `--pd-time-rate-max` | Maximum absolute PD slope in time (default: 0.5 polarization fraction/day) |
| `--nlive` | Number of live points (default: 500; polarized models) |
| `--safemode` | Use numerically safeguarded likelihood |
| `--phase-bins` | Number of equally spaced phase bins |
| `--phase-edges` | Custom increasing phase boundaries from 0 to 1; mutually exclusive with `--phase-bins` |
| `--outdir` | Custom output directory |
| `--plot` | Generate and display a posterior corner plot |
| `-v, --verbose` | Increase output verbosity |
| `--version` | Print version and contact information |
| `-h, --help` | Display available models and options |

---

## Output

- Model-specific output directories, including the version number, for example:
  - `<source>_scout_unpolar_v4.0`
  - `<source>_scout_const_v4.0`
  - `<source>_scout_rot_v4.0`
  - `<source>_scout_const_pa27_sigma5_v4.0`
  - `<source>_scout_energy_rot_rotmax200_v4.0`
  - `<source>_scout_energy_evol_agnostic_pmaxinf_v4.0`
  - `<source>_scout_evol_agnostic_pmax0.5_v4.0`
  - `_mucurve`, `_mucalibrated` and `_nobgflag` are added after the source name when those options are used.
- Bilby result files and `posterior_stokes.csv` for polarized models, including q, u, PD (fraction), EVPA (degrees, −90 to +90), and slope parameters as appropriate.
- `reference_metadata.json` for models with a reference time or energy.
- Console printout of posterior medians, 90% credible intervals, and log-evidence with sampling uncertainty.
- Optional corner plots (`--plot`).
- `unpolarized_evidence.json` for the analytical null model (no sampling uncertainty).
- Phase-resolved output includes numbered bin directories, `phase_edges.json`, and `phase_summary.csv`.

Evidence differences should be calculated between models fitted to the **same selected events**, using consistent likelihood conventions and documented priors. Use fresh output directories for repeat runs; existing directories are not overwritten or resumed.

---

## License
This is free research software provided as-is for scientific use.
You are welcome to redistribute it under certain conditions.
Licensed under the MIT License (see LICENSE file for details).

---

## Disclaimer
QUEEN-BEE comes with ABSOLUTELY NO WARRANTY.  

---

## Contact
For questions, please contact

[swatir@mit.edu](mailto:swatir@mit.edu)

---

## Citation  

If you use QUEEN-BEE in your research, please cite:  

Ravi, S., Ng, M., Marshall, H., and Gnarini A., *What’s the Buzz About GX 13+1? Constraining Coronal Geometry with QUEEN-BEE: A Bayesian Nested Sampling Framework for X-ray Polarization Rotation Analysis.* ApJ, 2026. [`10.3847/1538-4357/ae21bd`](https://ui.adsabs.harvard.edu/abs/2026ApJ...997...60R/abstract)

Ravi, S., Ng, M., Marshall, H., (2025) *QUEEN-BEE* [`10.5281/zenodo.17068831`](https://ui.adsabs.harvard.edu/abs/2025zndo..17068831S/abstract)
