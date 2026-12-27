# GAIN

**Rapid-Update Generative Data Assimilation with a Numerical Dynamical Core**

[Manuscript figures](#manuscript-figures) · [Revisions](#revision-candidates) · [Preliminary results](#preliminary-results) · [Model source](#model-source) · [中文改图指南](docs/zh.md)

Click a thumbnail to open the full figure. Each row links to its plotting code, table and input directory. All plots run on a CPU with the included data. The trained model is unnecessary for plotting.

## Redraw one figure

Use Python 3.11–3.13. Run these commands from a checkout or the extracted [ZIP](https://github.com/gaoshuojie6/GAIN/archive/refs/heads/master.zip).

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_figures.py rev06
```

Open `build/rev06.pdf`. Edit [Figure6.py](figures/rev06/Figure6.py) and repeat the last command. To compare both versions, run `python reproduce_figures.py fig06 rev06`. Outputs under `build/` are replaced on each run. The references and input data stay untouched.

For all 17 entries run `python reproduce_figures.py all`. Only `fig01` and `fig05` require TeX. See [setup and validation](docs/README.md) for dependencies and data conventions.

## Manuscript figures

Numbering follows the 25 December 2026 manuscript. The run key in each row is the argument to `reproduce_figures.py`.

| Preview | Figure and run key | Edit and inspect |
| --- | --- | --- |
| [<img src="docs/previews/fig01.png" width="185" alt="1 · Assimilation cycle">](figures/fig01/reference.pdf) | **1 · Assimilation cycle**<br>`fig01` | [Code](figures/fig01/fig1.tex) · [Table](figures/fig01/source.pdf) · [All files](figures/fig01/)<br>TikZ labels and arrows over clipped artwork |
| [<img src="docs/previews/fig02.png" width="185" alt="2 · Generative prior">](figures/fig02/reference.pdf) | **2 · Generative prior**<br>`fig02` | [Code](figures/fig02/fig2.py) · [Table](figures/fig02/data/spectra.csv) · [All files](figures/fig02/)<br>Maps, zonal means and spectra from three NetCDF files |
| [<img src="docs/previews/fig03.png" width="185" alt="3 · Local response">](figures/fig03/reference.pdf) | **3 · Local response**<br>`fig03` | [Code](figures/fig03/render.py) · [Table](figures/fig03/yagi_t500_section.csv) · [All files](figures/fig03/)<br>Paired jet and tropical cyclone fields in NPZ |
| [<img src="docs/previews/fig04.png" width="185" alt="4 · Cold start">](figures/fig04/reference.pdf) | **4 · Cold start**<br>`fig04` | [Code](figures/fig04/render.py) · [Table](figures/fig04/metrics.json) · [All files](figures/fig04/)<br>Noise-free observations, 10 members and ERA5 fields in NPZ |
| [<img src="docs/previews/fig05.png" width="185" alt="5 · Forecast error growth">](figures/fig05/reference.pdf) | **5 · Forecast error growth**<br>`fig05` | [Code](figures/fig05/render.py) · [Table](figures/fig05/data/RMSE_by_lead.csv) · [All files](figures/fig05/)<br>Matched forecasts from five NetCDF files, with IFS at 0 and 6 h |
| [<img src="docs/previews/fig06.png" width="185" alt="6 · Ensemble evolution">](figures/fig06/reference.pdf) | **6 · Ensemble evolution**<br>`fig06` | [Code](figures/fig06/render.py) · [Table](figures/fig06/tables/all_hours.csv) · [All files](figures/fig06/)<br>24 starts, three methods, 10 members. Scores and histograms in compressed JSON |
| [<img src="docs/previews/fig07.png" width="185" alt="7 · Ten days of cycling">](figures/fig07/reference.pdf) | **7 · Ten days of cycling**<br>`fig07` | [Code](figures/fig07/render.py) · [Table](figures/fig07/hourly.csv) · [All files](figures/fig07/)<br>One start, 241 times including initialization. Plots read scores.json |
| [<img src="docs/previews/fig08.png" width="185" alt="8 · Physical balance">](figures/fig08/reference.pdf) | **8 · Physical balance**<br>`fig08` | [Code](figures/fig08/render.py) · [Table](figures/fig08/summary.csv) · [All files](figures/fig08/)<br>Member diagnostics and ERA5 reference profiles |
| [<img src="docs/previews/fig09.png" width="185" alt="9 · Flow guidance">](figures/fig09/reference.pdf) | **9 · Flow guidance**<br>`fig09` | [Code](figures/fig09/render.py) · [Table](figures/fig09/data/profiles.csv) · [All files](figures/fig09/)<br>Spread strata and guidance weight maps in NPZ |
| [<img src="docs/previews/fig10.png" width="185" alt="10 · Observation sensitivity">](figures/fig10/reference.pdf) | **10 · Observation sensitivity**<br>`fig10` | [Code](figures/fig10/render.py) · [Table](figures/fig10/tables/scores.csv) · [All files](figures/fig10/)<br>Density, noise, land fraction and cadence. Plots read source.json |

## Revision candidates

The updated panels have separate keys so the manuscript versions remain reproducible.

| Preview | Figure and run key | Edit and inspect |
| --- | --- | --- |
| [<img src="docs/previews/rev01.png" width="185" alt="Updated schematic">](figures/rev01/reference.pdf) | **Updated schematic**<br>`rev01` | [Code](figures/rev01/labels.py) · [Table](figures/rev01/labels.csv) · [All files](figures/rev01/)<br>Edit 34 labels on the supplied PDF. The original drawing program is unavailable |
| [<img src="docs/previews/rev04.png" width="185" alt="4 · Noisy observations">](figures/rev04/reference.pdf) | **4 · Noisy observations**<br>`rev04` | [Code](figures/fig04/render.py) · [Table](figures/rev04/A0_figure4_paired_metrics.csv) · [All files](figures/rev04/)<br>Same map script, 3% observation noise. CSV includes both noise levels |
| [<img src="docs/previews/rev06.png" width="185" alt="6 · Free forecast control">](figures/rev06/reference.pdf) | **6 · Free forecast control**<br>`rev06` | [Code](figures/rev06/Figure6.py) · [Table](figures/rev06/Figure6.csv) · [All files](figures/rev06/)<br>Includes the no-assimilation run on shared verification points |
| [<img src="docs/previews/rev08.png" width="185" alt="8 · Balance by cycle">](figures/rev08/reference.pdf) | **8 · Balance by cycle**<br>`rev08` | [Code](figures/rev08/render.py) · [Table](figures/rev08/fig8_physical_balance.csv) · [All files](figures/rev08/)<br>Compare hours 0, 1 and 6 |
| [<img src="figures/S1/reference.png" width="185" alt="S1 · Cycling diagnostics">](figures/S1/reference.png) | **S1 · Cycling diagnostics**<br>`S1` | [Code](figures/S1/plot_s1.py) · [Table](figures/S1/figS1_cycling_diagnostics.csv) · [All files](figures/S1/)<br>Error evolution, innovation profiles and spectral amplitude ratios |

## Preliminary results

These experiments have limited coverage. The cold-start file uses the working name Figure 9. The manuscript’s Figure 9 analyzes flow guidance.

| Preview | Figure and run key | Edit and inspect |
| --- | --- | --- |
| [<img src="docs/previews/cold10.png" width="185" alt="Cold start vs. LETKF">](figures/cold10/reference.pdf) | **Cold start vs. LETKF**<br>`cold10` | [Code](figures/cold10/Figure9.py) · [Table](figures/cold10/Figure9.csv) · [All files](figures/cold10/)<br>**Preliminary.** 10 of 24 planned pairs across six dates. GAIN has 10 members and LETKF has 20 |
| [<img src="docs/previews/gfs.png" width="185" alt="GFS initialization">](figures/gfs/reference.pdf) | **GFS initialization**<br>`gfs` | [Code](figures/gfs/plot.py) · [Table](figures/gfs/scores.csv) · [All files](figures/gfs/)<br>**Single case.** 14 May 2024, 00–05 UTC. GFS F000 initialization and five hourly forecasts |

## Model source

The [SiD2 network](code/gain/ddsa_shared/nnet/SID.py), [diffusion sampler](code/gain/ddsa_shared/gsj_diffusion_v2.py), [assimilation routines](code/gain/utils/experiment_runtime/), [GMCORE](code/gmcore/) and [example driver](run_example.py) are available for inspection. The model run requires additional assets. The planned Zenodo bundle will add the weights, static fields and example data. This repository contains the numerical inputs for the figures.

## Contributing and credit

For a layout change, edit a renderer, regenerate the figure and include a before/after comparison in a pull request. Describe changes to data, cases or metrics separately. You can also [open an issue](https://github.com/gaoshuojie6/GAIN/issues/new) with the run key and panel letter.

See [license and data credits](LICENSES.md) and [citation metadata](CITATION.cff). Please cite the commit used for your work.
