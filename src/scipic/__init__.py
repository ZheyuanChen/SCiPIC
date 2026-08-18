"""Stratton--Chu preprocessing for EPOCH laser injection."""

from importlib.metadata import PackageNotFoundError, version

from .broadband import (
    BroadbandFieldChunk,
    BroadbandPropagationResult,
    iter_broadband_field_chunks,
    observation_partition,
    propagate_broadband_3d,
)
from .convergence import (
    QuadratureConvergenceLevel,
    QuadratureConvergenceResult,
    surface_quadrature_convergence,
)
from .diagnostics import (
    MaxwellResiduals,
    electromagnetic_energy_density,
    integrated_field_energy,
    integrated_poynting_flux,
    maxwell_residuals,
    relative_energy_error,
    time_domain_maxwell_residuals,
)
from .export import (
    EpochProfileExport,
    EpochPhaseDiagnostics,
    epoch_amplitude_phase,
    epoch_phase_diagnostics,
    export_epoch_profile,
)
from .fields import (
    ChromaticZernikePhase,
    IncidentFieldTM,
    FiniteRayleighTM01Beam3D,
    LinearPolarisedSuperGaussian3D,
    ParaxialGaussLaguerreBeam3D,
    RadiallyPolarisedSuperGaussian3D,
    TM01RadiallyPolarisedBeam3D,
    ZernikeWavefront,
    electric_from_magnetic_tm,
)
from .mirrors import (
    ContourQuadrature3D,
    ParabolicMirror2D,
    ParabolicMirror3D,
    SurfaceQuadrature3D,
)
from .pulse import (
    GaussianPulseSpectrum,
    SampledSpectrum,
    SuperGaussianSpectrum,
    electric_intensity,
    reconstruct_analytic_signal,
    reconstruct_complex_envelope,
)
from .profile2d import (
    BroadbandPropagation2DResult,
    Epoch2DPulseGeneration,
    generate_epoch2d_oap_pulse,
    propagate_broadband_2d,
)
from .solvers import evaluate_SC_2D, evaluate_SC_3D

try:
    __version__ = version("scipic")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "IncidentFieldTM",
    "ChromaticZernikePhase",
    "FiniteRayleighTM01Beam3D",
    "LinearPolarisedSuperGaussian3D",
    "ParaxialGaussLaguerreBeam3D",
    "RadiallyPolarisedSuperGaussian3D",
    "TM01RadiallyPolarisedBeam3D",
    "ZernikeWavefront",
    "EpochProfileExport",
    "EpochPhaseDiagnostics",
    "MaxwellResiduals",
    "BroadbandFieldChunk",
    "BroadbandPropagationResult",
    "BroadbandPropagation2DResult",
    "Epoch2DPulseGeneration",
    "QuadratureConvergenceLevel",
    "QuadratureConvergenceResult",
    "ParabolicMirror2D",
    "ParabolicMirror3D",
    "SurfaceQuadrature3D",
    "ContourQuadrature3D",
    "SuperGaussianSpectrum",
    "GaussianPulseSpectrum",
    "SampledSpectrum",
    "electric_from_magnetic_tm",
    "electric_intensity",
    "electromagnetic_energy_density",
    "integrated_field_energy",
    "integrated_poynting_flux",
    "iter_broadband_field_chunks",
    "maxwell_residuals",
    "observation_partition",
    "propagate_broadband_3d",
    "propagate_broadband_2d",
    "relative_energy_error",
    "surface_quadrature_convergence",
    "time_domain_maxwell_residuals",
    "epoch_amplitude_phase",
    "epoch_phase_diagnostics",
    "evaluate_SC_2D",
    "evaluate_SC_3D",
    "export_epoch_profile",
    "generate_epoch2d_oap_pulse",
    "reconstruct_analytic_signal",
    "reconstruct_complex_envelope",
]
