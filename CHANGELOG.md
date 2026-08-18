# Changelog

All notable SCiPIC changes are recorded here. Versions follow semantic
versioning.

## [Unreleased]

The next major version combines the project rename with an implementation,
physics and usability audit against Dumont (2017), Vallières (2023), Jolly
(2025), Fourmaux (2025), and the supplied Nielsen/SFQED CUDA reference.

### Breaking changes

- Renamed the project from **SCPIC** to **SCiPIC** to avoid collision with
  Popov's earlier PIC code.
- Renamed the Python distribution and import package from `scpic` to `scipic`.
- Renamed the EPOCH2D generation command to `scipic-generate-epoch2d`.
- Rejected `boundary_model="kirchhoff"` in the high-level 2D propagator. That
  representation requires independently known total boundary fields; the
  high-level path only has incident fields.
- Changed `RadiallyPolarisedSuperGaussian3D` to a regular radial envelope
  proportional to `(r/w0) exp[-(r/w0)**p]`. Use
  `TM01RadiallyPolarisedBeam3D` for the paper-accurate field.

Migration:

```python
# 1.x
import scpic

# 2.0
import scipic
```

```bash
# 1.x
python -m scpic.cli

# 2.0
python -m scipic.cli
# or
scipic-generate-epoch2d
```

Existing EPOCH simulations use already generated amplitude/phase files and do
not import SCiPIC at runtime. Preserve hash-pinned campaign profiles rather
than regenerating them only to change software version.

### Physics and numerical corrections

- Added an arbitrary `(E_x, E_z)` focal reference projection and rejected
  symmetry-zero or ill-conditioned normalisation components.
- Added the required `(2p + 1)` Gouy phase to radial Gauss--Laguerre mode `p`.
- Corrected the simplified radial super-Gaussian effective-area integral.
- Replaced cancellation-prone factorial Zernike evaluation with a stable
  Jacobi-polynomial form.
- Added carrier-frequency terms to Maxwell curl diagnostics for complex
  envelopes.
- Added full-field and carrier-envelope time-grid alias validation.

### Robustness and API

- Added enclosed low-amplitude component detection to phase-topology
  diagnostics, including grid-centred vortices.
- Added finite-value, shape, unit-normal, wavenumber and integer chunk checks
  to the 2D and 3D solvers.
- Made `propagate_broadband_3d()` expose its complete typed signature.
- Exposed `EpochProfileExport` and `scipic.__version__` at package level.
- Made individual amplitude and phase writes atomic and rejected colliding
  output paths.
- Made the documented paper benchmark create its output directory.
- Narrowed package claims from arbitrary mirror geometries to supported
  parabolic reflectors and custom surface quadratures.

### Documentation and validation

- Performed a detailed code and physics audit and incorporated its
  public-facing corrections and validation guidance into the documentation.
- Clarified the 2D cylindrical-model limitation, EPOCH component/orientation
  mapping, annular Zernike interpretation, phase-screen approximation,
  physical-optics assumptions and rim-term qualification.
- Added focused regression tests for every corrected defect.
- Retained bit-for-bit output on the validated OAP90/PEC/default-`E_z`
  campaign path when old and new code are run in the same environment.

### Known limitations

- EPOCH boundary orientation and array semantics are not yet represented by a
  labelled profile type.
- Amplitude, phase and manifest are not installed as one atomic bundle.
- Strong arbitrary phase screens need a local-angle/Maxwell-consistency
  preflight.
- Rim-term significance and physical-optics curvature assumptions remain
  geometry-specific qualifications.
- Production GPU/MPI scaling and independent high-NA 2D validation remain
  future work.

## [1.0.0] - 2026-08-18

First public archival release of the implementation used to generate the
documented EPOCH2D campaign profiles. It preserves the `scpic` distribution,
import package and commands used by that campaign.

[Unreleased]: https://github.com/ZheyuanChen/SCiPIC/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/ZheyuanChen/SCiPIC/releases/tag/v1.0.0
