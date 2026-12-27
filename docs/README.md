# Reproducing and revising GAIN figures

The [figure index](../README.md) follows manuscript numbering. Archived filenames and internal experiment IDs can predate that numbering. Each row identifies the correct script and input directory. See the [Chinese editing guide](zh.md) for a worked example.

## Environment

Python 3.13 with NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, xarray 2025.10.1, netCDF4 1.7.4, Matplotlib 3.10.7, Cartopy 0.25.0 and pypdf 6.10.0 was used for the initial figure check. Install [plot dependencies](../requirements.txt) separately from the model environment. On Windows use `.\.venv\Scripts\Activate.ps1` in PowerShell.

For the original schematic install pdfLaTeX, TikZ, standalone, AMS fonts and Helvetica support. The forecast comparison uses pdfTeX to set its print width. All other entries work without a TeX installation. Cartopy uses the included Natural Earth coastline files.

## Workflow

The [launcher](../reproduce_figures.py) copies the requested input directory to a temporary directory, loads the shared [style](../figures/plot_style/) and exports to `build/`. Repeated runs overwrite that key's output. Check for a successful exit before using a file from a previous run. Edit the source file linked from the index. Update a reference or thumbnail only after review.

- For the manuscript Figure 6, the renderer reads compressed per-case scores, including the spread histograms. The CSV tables summarize the data at different levels. The uniform coefficient is labeled Static guidance. The revised Figure 6 uses a separate CSV on common verification support with the free forecast.
- The [resampling schedule](../figures/metadata/date_draws.csv) contains 10,000 draws over 12 dates. When two starts per date are used, resample both together. The forecast comparison has a single 00 UTC start per date.
- Figure 2 spectra and Figure 7 hourly CSVs are convenient exports of the original NetCDF and JSON data. The script reads the original arrays. Figure 4 uses one renderer for both noise settings, substituting only the local fields archive. Preserve masks, coordinates and units when comparing results.
- The updated schematic has an editable label table on top of the supplied artwork. Blank replacement text retains the original string. Modified labels use Helvetica and printable ASCII. Check the fit after moving or resizing a label.
- The preliminary cold-start comparison covers 10 paired cases over six dates, with different screening by method. The GFS experiment is a single run using one forecast cycle. Neither supports conclusions about the full set of 24 starts.

## Checks

```sh
python -m unittest discover -s test
python reproduce_figures.py all
```

The fast checks cover source files, the two observation-noise settings, paired hour-six scores, hourly data and case counts. At hour six, the 24-start mean Z500 RMSE is 10.466 gpm for observations alone, 9.579 for static guidance and 9.406 for flow guidance.

For visual review, compare the output with the corresponding reference at the same size. In the first local check, 15 of 17 renders matched their references at pixel level using Poppler with a 950-pixel longest edge for PDFs and native resolution for the PNG. The mean absolute RGB differences on a 0–255 scale for fig04 and rev04 were 0.0064 and 0.0025. The printed scores matched. Fonts, rasterization and library versions can change the result.

## Model and data boundary

The [model entry point](../run_example.py) connects the [prior and diffusion code](../code/gain/ddsa_shared/), [guidance routines](../code/gain/utils/experiment_runtime/) and [GMCORE](../code/gmcore/). The [configuration](../example/config.json) records seeds and settings. The [Linux model environment](../requirements-model.txt) and [native build](../native/build.sh) are independent of figure generation.

A complete example also needs a trained checkpoint, normalization and static fields, terrain, ERA5 inputs, observation keys, observation geometry and forecast backgrounds. These are reserved for the planned Zenodo distribution. Figure-level checks do not validate a new training run or coupled forecast. See [attribution](../LICENSES.md) for data and software credits.
