# Releases

## [Unreleased]

### 🚨 Breaking Changes

### ✨ New Features

* Option to compute in/outflow for transports ([#22](https://github.com/nansencenter/xhycom/pull/22))
* Option to read in surface files (archs). ([#18](https://github.com/nansencenter/xhycom/pull/18))

### 🐛 Bug Fixes

* Fix transport and regrid for non-lat/lon grids (e.g. stereographic) ([#21](https://github.com/nansencenter/xhycom/pull/21))
* `transport` and `section_flux_density`: compute the layer thickness at a C-grid face as HYCOM's `dpu`/`dpv` (interface depths averaged across the face, clipped at the shallower bottom) instead of the plain average of the two cell thicknesses. The old average let deep layers carry flow through the walls of bottom steps. Transports through shallow or sloping sections change, by up to ~40% in narrow straits; recompute stored transports.

### 📚 Documentation

* Add conda and PyPI badges to README ([#20](https://github.com/nansencenter/xhycom/pull/20))
* Add Zarr documentation ([#28](https://github.com/nansencenter/xhycom/pull/28))

### 🔧 Internal

* Clean up dependencies ([#27](https://github.com/nansencenter/xhycom/pull/27))
* Require Python >=3.10 ([#30](https://github.com/nansencenter/xhycom/pull/30))

## v0.2.0 (August 13, 2026)

### ✨ New Features

* Transport calculations and cross-section plots ([#10](https://github.com/nansencenter/xhycom/pull/10))

## v0.1.1 (August 3, 2026)

### 🐛 Bug Fixes

* Fix xgcm-related bug and pin xgcm ([#14](https://github.com/nansencenter/xhycom/pull/14))

### 📚 Documentation

* Installation instructions for Conda and Pip ([#13](https://github.com/nansencenter/xhycom/pull/13))

### 🔧 Internal

* Proper PyPI publishing ([#13](https://github.com/nansencenter/xhycom/pull/13))
* Make codecov not block PRs ([#15](https://github.com/nansencenter/xhycom/pull/15))
* Switch to dynamic versioning via setuptools-scm ([#17](https://github.com/nansencenter/xhycom/pull/17))

## v0.1.0 (July 9, 2026)

### ✨ New Features

* Release notes ([#7](https://github.com/nansencenter/xhycom/pull/7))

### 📚 Documentation

* Overhaul landing page ([#9](https://github.com/nansencenter/xhycom/pull/9))
* More readable plots ([#11](https://github.com/nansencenter/xhycom/pull/11))

### 🔧 Internal

* Prepare for PyPI and Conda releases ([#12](https://github.com/nansencenter/xhycom/pull/12))


---
