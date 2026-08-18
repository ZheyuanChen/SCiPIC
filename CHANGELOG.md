# Changelog

All notable SCiPIC changes are recorded here. Versions follow semantic
versioning.

## [1.0.0]

First public research release. This release preserves the original **SCPIC**
project identity in the `scpic` distribution, import package, and
`scpic-generate-epoch2d` command used to generate and validate campaign
profiles. Public documentation uses the current project name, SCiPIC.

This is an archival release of the implementation used for the documented 2D
EPOCH campaign. Later releases add stricter validation and corrections to
non-campaign three-dimensional and diagnostic paths; archived campaign
profiles do not need to be regenerated solely to adopt those releases.

The release includes:

- two-dimensional TM and three-dimensional vector physical-optics
  Stratton--Chu propagation;
- broadband reconstruction and EPOCH amplitude/phase export;
- parabolic-mirror geometry, wavefront and space-time-coupling models;
- paper benchmarks, convergence utilities and field diagnostics; and
- local EPOCH2D and EPOCH3D integration cases.

[1.0.0]: https://github.com/ZheyuanChen/SCiPIC/releases/tag/v1.0.0
