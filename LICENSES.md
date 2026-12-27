# Source attribution and reuse

| Material | Terms and credit |
| --- | --- |
| GAIN source, analysis and plotting scripts | MIT. See [license](licenses/MIT.txt). Original copyright notices in shared code remain in force. |
| Author-owned numerical figure products | [Creative Commons Attribution 4.0](licenses/CC-BY-4.0.txt). Credit the contributors and cite the version of this archive and the associated paper. Indicate any changes. |
| GMCORE | Copyright © 2019 Li Dong. See the MIT notice at `code/gmcore/LICENSE` and retain third-party notices including the FIONA license. [Upstream project](https://gitee.com/dongli85/GMCORE). |
| ERA5 inputs and derived statistics | Copernicus Climate Change Service (C3S), produced by ECMWF. Retain the applicable dataset terms and attribution. |
| Terrain | NOAA National Centers for Environmental Information, [ETOPO1](https://doi.org/10.7289/V5C8276M). |
| Map outlines | [Natural Earth](https://www.naturalearthdata.com/), public domain. |

## Source datasets

[ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6) and [ERA5 single levels](https://doi.org/10.24381/cds.adbb2d47) provide the atmospheric fields, surface pressure and land mask. The study used 2016–2023 for the prior and 2024 for evaluation. The IFS comparison uses [ECMWF operational forecasts](https://registry.opendata.aws/ecmwf-forecasts/) at the 12 monthly 00 UTC starts, at leads 0 and 6 h. The archive supplies derived scores for that comparison.

Contains modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

Third-party source, data and dependencies retain their respective terms. No license here supersedes them. The research data terms cover author-owned material only.

## Figure revisions

The forecast comparison includes derived Pangu-Weather and NeuralGCM errors. The GFS diagnostic uses NCEP Global Forecast System forecasts from 14 May 2024 verified against ERA5. The cold-start comparison uses scores from PDAF LETKF. This distribution includes the plotted diagnostics and credits each system separately. The GMCORE and FIONA notices are included in [GMCORE](code/gmcore/LICENSE) and [FIONA](code/gmcore/lib/fiona/LICENSE).
