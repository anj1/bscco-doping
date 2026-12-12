# External input register

`moree6.csv` contains manual marker centers in native image pixels, row zero at the top, from Fig. 6 on p. 19 of [Morée et al. v2](https://arxiv.org/pdf/2206.01510v2) ([journal](https://doi.org/10.1103/PhysRevB.106.235150)). SHA-256 of the PDF retrieved from the unversioned arXiv PDF link was `bfe41fb22bcd80a21b1e14e25d5a6b2e36d1fc6d859d033d3e1e8447baae4d64`. Use `pdfimages -f 19 -l 19 -png file.pdf moree` and inspect the 3900 by 900 RGB panel. Horizontal calibration uses 2.20 to 2.60 Å at columns 273 to 701 of the first panel. The next four repeat the scale, offset by 774, 1548, 2321 and 3095 columns. Blue and green are Bi-2212 at fixed buckling, yellow at the realistic single geometry. Dark outlines on overlapping marks and dashed lines motivate a ±3 pixel digitization sensitivity, not a confidence interval. The U and |t| readings are used, the other three check consistency. Crosses and circles at a common position count once. The values are from GGA+cRPA, distinct from the cGW table.

Other public inputs already in this repository include the four geometry files in `microscopic/inputs`, normal-state bilayer parameters in `bilayer.py`, Cu and O spectra in `inputs`, and the quasiparticle trace in `results/sis_trace.csv`. Source details are given in the article supplement. The three-band hopping constants in the OSF analysis notebook are labeled Bi-2201 and have not been used for Bi-2212.

## Signed surface transfer

[wannier.json](wannier.json) contains calculated hopping integrals in eV, derived by [wannier.py](../wannier.py) from the [Bi-2212 surface orbital distributed by Andreas Kreisel](https://itp.uni-frankfurt.de/~kreisel/tb_models/1band/bscco_ak/model.php). The input is the author's [separate Wannier archive](https://itp.uni-frankfurt.de/~kreisel/tb_models/1band/bscco_ak/1band_bscco_Wannier.tar.gz), SHA-256 `872ffc67b540a004e4c9cba507e3429e3a781e0de4b1ed00d5ff0bf53fdfbcb3`. Only the derived transfer tables are stored here. Recompute with

```sh
curl -fLsS -o /tmp/bscco-Wannier.tar.gz https://itp.uni-frankfurt.de/~kreisel/tb_models/1band/bscco_ak/1band_bscco_Wannier.tar.gz
bridge/run.sh wannier.py /tmp/bscco-Wannier.tar.gz --check
```

The script reads the named XSF and VESTA records without extracting archive paths. It uses the 101³ distributed values ordered with x varying fastest. The VESTA field cell (19.15, 19.15, 15.445) Å spans five square cells of side 3.83 Å and half the slab repeat. This differs from the 36.2, 36.2, 15.3568 extents in the raw XSF data block. The metric choice is independently supported by the 20-sample repeat of the sharp Cu features, the maximum next to the top copper at slice 11, and the Bi layer near slice 40. Use the supplied data file rather than inferring its dimensions from a grid described in the paper. The sampled field is normalized by its discrete volume integral. Its finite span and its normalization are assumptions when predicting absolute current.

Each transfer row stores the independent values in one octant of the square. The four variants use integral or half-integral relative displacements, the second-order derivative instead of the fourth-order stencil, and a dividing plane displaced outward from the midpoint by three z intervals on the sample side. [Surface.md](../Surface.md) defines the model. The projection from a specific surface orbital to the moving, structurally modulated junction is a hypothesis, separate from the archived charge or electronic coefficients.
