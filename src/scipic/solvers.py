"""Two- and three-dimensional physical-optics propagation integrals."""

import numpy as np
from scipy.special import hankel1

from .fields import C
from .mirrors import ContourQuadrature3D, SurfaceQuadrature3D


def evaluate_SC_2D(
    x_obs,
    z_obs,
    x_m,
    z_m,
    nx,
    nz,
    dl,
    By_inc,
    dBy_dn_inc,
    k,
    *,
    boundary_model="pec_physical_optics",
    chunk_size=64,
):
    """Evaluate the 2D boundary integral for a reflected TM field.

    The default ``pec_physical_optics`` model applies the physical-optics
    boundary values for a perfectly conducting mirror: the tangential
    magnetic field is twice the incident value and its normal derivative is
    zero.  ``kirchhoff`` retains the generic boundary representation
    ``By*dG/dn - G*dBy/dn`` for callers that already know both total boundary
    values; incident-field values alone must not be used with that model.
    """
    x_obs = np.asarray(x_obs, dtype=float)
    z_obs = np.asarray(z_obs, dtype=float)
    if (
        x_obs.shape != z_obs.shape
        or x_obs.ndim != 1
        or np.any(~np.isfinite(x_obs))
        or np.any(~np.isfinite(z_obs))
    ):
        raise ValueError(
            "x_obs and z_obs must be finite one-dimensional arrays of equal shape"
        )
    x_m = np.asarray(x_m, dtype=float)
    z_m = np.asarray(z_m, dtype=float)
    nx = np.asarray(nx, dtype=float)
    nz = np.asarray(nz, dtype=float)
    By_inc = np.asarray(By_inc, dtype=complex)
    surface = (x_m, z_m, nx, nz, By_inc)
    if len({v.shape for v in surface}) != 1 or surface[0].ndim != 1:
        raise ValueError(
            "all mirror-surface arrays must be one-dimensional and equal-sized"
        )
    if len(x_m) == 0 or any(np.any(~np.isfinite(values)) for values in surface):
        raise ValueError("mirror-surface arrays must be non-empty and finite")
    normal_magnitudes = np.hypot(nx, nz)
    if not np.allclose(normal_magnitudes, 1.0, rtol=1e-7, atol=1e-12):
        raise ValueError("mirror normals must be unit vectors")
    dl = np.asarray(dl, dtype=float)
    if dl.ndim > 0 and dl.shape != surface[0].shape:
        raise ValueError(
            "dl must be scalar or have the same shape as the mirror arrays"
        )
    if np.any(~np.isfinite(dl)):
        raise ValueError("dl must be finite")
    k = float(k)
    if not np.isfinite(k) or k <= 0:
        raise ValueError("k must be positive and finite")
    if boundary_model not in {"pec_physical_optics", "kirchhoff"}:
        raise ValueError("unknown boundary_model")
    if boundary_model == "kirchhoff":
        dBy_dn_inc = np.asarray(dBy_dn_inc, dtype=complex)
        if dBy_dn_inc.shape != surface[0].shape or np.any(~np.isfinite(dBy_dn_inc)):
            raise ValueError("dBy_dn_inc must be finite and match the mirror arrays")

    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    By_obs = np.zeros(x_obs.shape, dtype=complex)

    # Each temporary array has shape (chunk_size, n_surface). This removes the
    # Python loop over observation points without allocating the complete
    # campaign grid at once.
    for start in range(0, len(x_obs), chunk_size):
        stop = min(start + chunk_size, len(x_obs))
        dx = x_obs[start:stop, None] - x_m[None, :]
        dz = z_obs[start:stop, None] - z_m[None, :]
        R = np.sqrt(dx**2 + dz**2)

        if np.any(R == 0):
            raise ValueError(
                "observation points must not lie on the integration surface"
            )

        # Outgoing Green function for the exp(-i*omega*t) convention.
        G = 0.25j * hankel1(0, k * R)

        # dH_0^(1)(u)/du = -H_1^(1)(u). The leading minus sign in dR/dn
        # below appears because dx and dz point from source to observation.
        dG_dR = -0.25j * k * hankel1(1, k * R)
        dR_dn = -(dx * nx + dz * nz) / R
        dG_dn = dG_dR * dR_dn

        if boundary_model == "pec_physical_optics":
            integrand = 2.0 * By_inc[None, :] * dG_dn
        else:
            integrand = By_inc[None, :] * dG_dn - G * dBy_dn_inc[None, :]
        By_obs[start:stop] = np.sum(integrand * dl, axis=1)

    return By_obs


def _validate_vector_field(values, n_points, name):
    values = np.asarray(values, dtype=complex)
    if values.shape != (n_points, 3):
        raise ValueError(f"{name} must have shape ({n_points}, 3)")
    if np.any(~np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    return values


def _source_gradient_green(observation_points, source_points, k):
    """Return ``exp(ikR)/R`` and its source-position gradient."""
    displacement = observation_points[:, None, :] - source_points[None, :, :]
    distance = np.linalg.norm(displacement, axis=2)
    if np.any(distance == 0):
        raise ValueError("observation points must not lie on the integration surface")
    exponential = np.exp(1j * k * distance)
    green = exponential / distance
    radial_derivative = exponential * (1j * k * distance - 1) / distance**2
    gradient_source = (
        -(displacement / distance[:, :, None]) * radial_derivative[:, :, None]
    )
    return green, gradient_source


def _select_array_backend(backend):
    """Select an array module and the corresponding host conversion function."""
    if backend == "numpy":
        return np, np.asarray
    if backend == "cupy":
        try:
            import cupy as cp
        except ImportError as error:
            raise ImportError(
                "backend='cupy' requires a CuPy build matching the installed CUDA runtime"
            ) from error
        return cp, cp.asnumpy
    raise ValueError("backend must be 'numpy' or 'cupy'")


def _source_gradient_green_backend(observation_points, source_points, k, xp):
    """Backend-independent form of :func:`_source_gradient_green`."""
    displacement = observation_points[:, None, :] - source_points[None, :, :]
    distance = xp.linalg.norm(displacement, axis=2)
    singular = xp.any(distance == 0)
    if hasattr(singular, "item"):
        singular = singular.item()
    if singular:
        raise ValueError("observation points must not lie on the integration surface")
    exponential = xp.exp(1j * k * distance)
    green = exponential / distance
    radial_derivative = exponential * (1j * k * distance - 1) / distance**2
    gradient_source = (
        -(displacement / distance[:, :, None]) * radial_derivative[:, :, None]
    )
    return green, gradient_source


def evaluate_SC_3D(
    observation_points,
    surface,
    E_inc,
    B_inc,
    k,
    *,
    chunk_size=64,
    contours=(),
    B_inc_contours=(),
    backend="numpy",
):
    """Evaluate the physical-optics Stratton--Chu reflected field in 3D.

    This is the open-surface formula used by Vallières et al.  The surface
    contribution is always included.  Optional oriented contour data adds
    the electric-field rim term retained in Dumont et al. (2017).

    Parameters use SI units.  Because the papers write the formula with
    ``c = 1``, the electric-field terms containing an incident magnetic
    field include the explicit factor ``c`` here.  ``backend='cupy'`` moves
    each observation chunk and the fixed surface data to a CUDA device, but
    still returns NumPy arrays and leaves ``'numpy'`` as the reference path.
    """
    observation_points = np.asarray(observation_points, dtype=float)
    if (
        observation_points.ndim != 2
        or observation_points.shape[1] != 3
        or np.any(~np.isfinite(observation_points))
    ):
        raise ValueError("observation_points must be a finite array with shape (n, 3)")
    if not isinstance(surface, SurfaceQuadrature3D):
        raise TypeError("surface must be a SurfaceQuadrature3D")
    k = float(k)
    if not np.isfinite(k) or k <= 0:
        raise ValueError("k must be positive and finite")
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    xp, to_numpy = _select_array_backend(backend)

    surface_points = np.asarray(surface.points, dtype=float)
    surface_normals = np.asarray(surface.normals, dtype=float)
    surface_weights = np.asarray(surface.weights, dtype=float)
    if (
        surface_points.ndim != 2
        or surface_points.shape[1] != 3
        or len(surface_points) == 0
        or np.any(~np.isfinite(surface_points))
    ):
        raise ValueError("surface points must be a non-empty finite (n, 3) array")
    n_surface = len(surface_points)
    E_inc = _validate_vector_field(E_inc, n_surface, "E_inc")
    B_inc = _validate_vector_field(B_inc, n_surface, "B_inc")
    if surface_normals.shape != (n_surface, 3) or np.any(~np.isfinite(surface_normals)):
        raise ValueError("surface normals must be finite with shape (n, 3)")
    if not np.allclose(
        np.linalg.norm(surface_normals, axis=1),
        1.0,
        rtol=1e-7,
        atol=1e-12,
    ):
        raise ValueError("surface normals must be unit vectors")
    if surface_weights.shape != (n_surface,) or np.any(~np.isfinite(surface_weights)):
        raise ValueError("surface weights must be finite with shape (n,)")

    if isinstance(contours, ContourQuadrature3D):
        contours = (contours,)
    else:
        contours = tuple(contours)
    B_inc_contours = tuple(B_inc_contours)
    if len(contours) != len(B_inc_contours):
        raise ValueError("each contour needs corresponding incident B fields")

    validated_contours = []
    for contour, B_contour in zip(contours, B_inc_contours):
        if not isinstance(contour, ContourQuadrature3D):
            raise TypeError("contours must contain ContourQuadrature3D objects")
        contour_points = np.asarray(contour.points, dtype=float)
        contour_normals = np.asarray(contour.normals, dtype=float)
        contour_d_ell = np.asarray(contour.d_ell, dtype=float)
        if (
            contour_points.ndim != 2
            or contour_points.shape[1] != 3
            or len(contour_points) == 0
            or np.any(~np.isfinite(contour_points))
        ):
            raise ValueError("contour points must be a non-empty finite (n, 3) array")
        n_contour = len(contour_points)
        B_contour = _validate_vector_field(B_contour, n_contour, "B_inc_contour")
        if (
            contour_normals.shape != (n_contour, 3)
            or contour_d_ell.shape != (n_contour, 3)
            or np.any(~np.isfinite(contour_normals))
            or np.any(~np.isfinite(contour_d_ell))
        ):
            raise ValueError(
                "contour normals and d_ell must be finite with shape (n, 3)"
            )
        if not np.allclose(
            np.linalg.norm(contour_normals, axis=1),
            1.0,
            rtol=1e-7,
            atol=1e-12,
        ):
            raise ValueError("contour normals must be unit vectors")
        validated_contours.append(
            (contour_points, contour_normals, contour_d_ell, B_contour)
        )

    n_observation = len(observation_points)
    electric = np.zeros((n_observation, 3), dtype=complex)
    magnetic = np.zeros((n_observation, 3), dtype=complex)
    surface_points_backend = xp.asarray(surface_points)
    surface_normals_backend = xp.asarray(surface_normals)
    surface_weights_backend = xp.asarray(surface_weights)
    E_inc_backend = xp.asarray(E_inc)
    B_inc_backend = xp.asarray(B_inc)
    normal_cross_B = xp.cross(surface_normals_backend, B_inc_backend)
    normal_dot_E = xp.sum(surface_normals_backend * E_inc_backend, axis=1)
    # The contour scalar is independent of observation position. Reducing it
    # here avoids repeating the two vector products in every chunk.
    contour_backend = []
    for contour_points, contour_normals, contour_d_ell, B_contour in validated_contours:
        contour_points = xp.asarray(contour_points)
        contour_normals = xp.asarray(contour_normals)
        B_contour_backend = xp.asarray(B_contour)
        tangential_B = xp.cross(
            contour_normals, xp.cross(contour_normals, B_contour_backend)
        )
        line_scalar = xp.sum(tangential_B * xp.asarray(contour_d_ell), axis=1)
        contour_backend.append((contour_points, line_scalar))
    factor = 1 / (2 * np.pi)

    for start in range(0, n_observation, chunk_size):
        stop = min(start + chunk_size, n_observation)
        observation_backend = xp.asarray(observation_points[start:stop])
        green, gradient = _source_gradient_green_backend(
            observation_backend, surface_points_backend, k, xp
        )
        electric_integrand = (
            1j * k * C * normal_cross_B[None, :, :] * green[:, :, None]
            + normal_dot_E[None, :, None] * gradient
        )
        magnetic_integrand = xp.cross(normal_cross_B[None, :, :], gradient, axis=-1)
        electric_chunk = factor * xp.sum(
            electric_integrand * surface_weights_backend[None, :, None], axis=1
        )
        magnetic_chunk = factor * xp.sum(
            magnetic_integrand * surface_weights_backend[None, :, None], axis=1
        )

        for contour_points, line_scalar in contour_backend:
            _, contour_gradient = _source_gradient_green_backend(
                observation_backend, contour_points, k, xp
            )
            electric_chunk -= (
                C
                * factor
                / (1j * k)
                * xp.sum(contour_gradient * line_scalar[None, :, None], axis=1)
            )

        electric[start:stop] = to_numpy(electric_chunk)
        magnetic[start:stop] = to_numpy(magnetic_chunk)

    return electric, magnetic
