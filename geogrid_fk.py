"""
GeoGrid - surface gridding by non-stationary factorial kriging.

Replaces the previous griddata + best-fit-plane blending.

Model
-----
    Z(x) = m(x) + Y_long(x) + Y_short(x) + e(x)

    m(x)     : drift (polynomial, re-estimated in every local neighbourhood
               -> non-stationary mean, universal-kriging style)
    Y_long   : long-range (regional) spherical component
    Y_short  : short-range (local) spherical component
    e(x)     : nugget (noise / measurement error)

The nested variogram (nugget + short sph + long sph) is fitted automatically
to residuals after removing a global plane, or can be supplied by the user.
Every component is estimated separately by factorial kriging with a moving
neighbourhood; the gridded surface is a weighted sum of the components,
controlled by the smoothness parameter (0 = global best-fit plane,
1 = honour all data points).
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree, Delaunay
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Variogram / covariance helpers
# ---------------------------------------------------------------------------
def _sph_cov(h, sill, rng):
    """Spherical covariance C(h) = sill * (1 - 1.5 h/a + 0.5 (h/a)^3), 0 for h >= a."""
    r = np.minimum(h / rng, 1.0)
    return sill * (1.0 - 1.5 * r + 0.5 * r ** 3)


def _model_gamma(h, nugget, c1, a1, c2, a2):
    g = c1 - _sph_cov(h, c1, a1) + c2 - _sph_cov(h, c2, a2)
    return np.where(h > 0, nugget + g, 0.0)


class SurfaceGridder:
    """
    Grid scattered X, Y, Z surface data with non-stationary factorial kriging.

    Parameters
    ----------
    x, y, z : array-like
        Coordinates and values of the scattered surface points.
    """

    COMPONENTS = ("drift", "long", "short", "noise")

    def __init__(self, x, y, z):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.z = np.asarray(z, dtype=float)
        self.xy = np.c_[self.x, self.y]
        self.model = None           # dict: nugget, c1, a1 (short), c2, a2 (long)
        self.experimental = None    # (lag centres, gamma, pair counts)
        self.components = None      # dict of gridded components after create_grid
        self.variance = None        # kriging variance of the drift+residual estimate

    # ------------------------------------------------------------------ drift
    def fit_plane(self):
        """Global least-squares plane z = a*x + b*y + c (used for variogram detrending)."""
        A = np.c_[self.x, self.y, np.ones_like(self.x)]
        coeffs, *_ = np.linalg.lstsq(A, self.z, rcond=None)
        return coeffs

    @staticmethod
    def _drift_basis(xy, order, centre, scale):
        u = (xy - centre) / scale
        cols = [np.ones(len(u))]
        if order >= 1:
            cols += [u[:, 0], u[:, 1]]
        if order >= 2:
            cols += [u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2]
        return np.column_stack(cols)

    # -------------------------------------------------------------- variogram
    def experimental_variogram(self, n_lags=15, max_lag=None):
        """Omnidirectional experimental variogram of residuals from the global plane."""
        a, b, c = self.fit_plane()
        r = self.z - (a * self.x + b * self.y + c)
        i, j = np.triu_indices(len(r), k=1)
        d = np.hypot(self.x[i] - self.x[j], self.y[i] - self.y[j])
        sq = 0.5 * (r[i] - r[j]) ** 2
        if max_lag is None:
            max_lag = d.max() / 2.0
        edges = np.linspace(0, max_lag, n_lags + 1)
        lag, gam, cnt = [], [], []
        for k in range(n_lags):
            m = (d > edges[k]) & (d <= edges[k + 1])
            if m.sum() > 0:
                lag.append(d[m].mean())
                gam.append(sq[m].mean())
                cnt.append(m.sum())
        self.experimental = (np.array(lag), np.array(gam), np.array(cnt))
        return self.experimental

    def fit_variogram(self, n_lags=15, max_lag=None):
        """
        Fit nugget + short spherical + long spherical to the experimental variogram
        (weighted least squares, weights = pair counts). Stores result in self.model.
        """
        lag, gam, cnt = self.experimental_variogram(n_lags, max_lag)
        var = max(gam.max(), 1e-12)
        L = lag.max()
        w = np.sqrt(cnt)

        def resid(p):
            return w * (_model_gamma(lag, *p) - gam)

        p0 = [0.1 * var, 0.4 * var, 0.2 * L, 0.5 * var, 0.8 * L]
        lo = [0, 0, 1e-3 * L, 0, 1e-3 * L]
        hi = [2 * var, 2 * var, 3 * L, 2 * var, 3 * L]
        p = least_squares(resid, p0, bounds=(lo, hi)).x
        nug, c1, a1, c2, a2 = p
        if a1 > a2:  # keep "short" as the shorter structure
            c1, a1, c2, a2 = c2, a2, c1, a1
        self.model = dict(nugget=nug, c1=c1, a1=a1, c2=c2, a2=a2)
        return self.model

    def set_variogram(self, nugget, short_sill, short_range, long_sill, long_range):
        """Set the nested variogram manually instead of fitting it."""
        self.model = dict(nugget=nugget, c1=short_sill, a1=short_range,
                          c2=long_sill, a2=long_range)
        return self.model

    # -------------------------------------------------------- factorial kriging
    def _krige(self, targets, n_neighbors, drift_order, chunk=2000):
        """
        Factorial kriging at target points. Returns dict of component estimates
        and the kriging variance of the noise-filtered estimate.
        """
        if self.model is None:
            self.fit_variogram()
        m = self.model
        n = len(self.z)
        k = min(n_neighbors, n)
        nd = {0: 1, 1: 3, 2: 6}[drift_order]
        if k < nd + 1:
            raise ValueError("Too few neighbours for the chosen drift order.")

        tree = cKDTree(self.xy)
        centre = self.xy.mean(axis=0)
        scale = max(np.ptp(self.xy, axis=0).max(), 1e-12)
        F_all = self._drift_basis(self.xy, drift_order, centre, scale)
        F_tgt = self._drift_basis(targets, drift_order, centre, scale)

        out = {c: np.empty(len(targets)) for c in self.COMPONENTS}
        kvar = np.empty(len(targets))
        c_total = m["c1"] + m["c2"]

        for s in range(0, len(targets), chunk):
            t = targets[s:s + chunk]
            nt = len(t)
            dist, idx = tree.query(t, k=k)
            if k == 1:
                dist, idx = dist[:, None], idx[:, None]
            P = self.xy[idx]                                   # (nt,k,2)
            Zn = self.z[idx]                                   # (nt,k)
            Fn = F_all[idx]                                    # (nt,k,nd)

            Dij = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
            C = _sph_cov(Dij, m["c1"], m["a1"]) + _sph_cov(Dij, m["c2"], m["a2"])
            C += m["nugget"] * np.eye(k)[None]
            C += 1e-10 * max(c_total + m["nugget"], 1e-12) * np.eye(k)[None]

            # Universal kriging matrix [[C, F],[F', 0]]
            A = np.zeros((nt, k + nd, k + nd))
            A[:, :k, :k] = C
            A[:, :k, k:] = Fn
            A[:, k:, :k] = np.transpose(Fn, (0, 2, 1))

            # Right-hand sides: one column per component
            c_short = _sph_cov(dist, m["c1"], m["a1"])
            c_long = _sph_cov(dist, m["c2"], m["a2"])
            c_noise = np.where(dist < 1e-9 * scale, m["nugget"], 0.0)
            B = np.zeros((nt, k + nd, 4))
            B[:, k:, 0] = F_tgt[s:s + chunk]       # drift: unbiased for f(x0)
            B[:, :k, 1] = c_long                   # long-range: sum(lambda f) = 0
            B[:, :k, 2] = c_short                  # short-range
            B[:, :k, 3] = c_noise                  # noise

            sol = np.linalg.solve(A, B)
            lam = sol[:, :k, :]
            est = np.einsum("tk,tkc->tc", Zn, lam)
            for ci, cname in enumerate(self.COMPONENTS):
                out[cname][s:s + chunk] = est[:, ci]

            # Kriging variance of drift+long+short (universal kriging, noise filtered)
            rhs = np.zeros((nt, k + nd))
            rhs[:, :k] = c_short + c_long
            rhs[:, k:] = F_tgt[s:s + chunk]
            w = np.linalg.solve(A, rhs[..., None])[..., 0]
            kvar[s:s + chunk] = c_total - np.einsum("ti,ti->t", w, rhs)

        return out, np.maximum(kvar, 0.0)

    @staticmethod
    def smoothness_weights(smoothness):
        """
        Map smoothness (0..1) to weights.
            0.0 -> global best-fit plane (straight plane through the points)
            1/3 -> local drift
            2/3 -> local drift + long-range
            1.0 -> drift + long + short + noise (honours all points exactly)
        Each band blends linearly into the next.
        """
        s = float(np.clip(smoothness, 0.0, 1.0))
        wd = float(np.clip(3 * s, 0, 1))
        wl = float(np.clip(3 * s - 1, 0, 1))
        ws = float(np.clip(3 * s - 2, 0, 1))
        return {"plane": 1 - wd, "drift": wd, "long": wl, "short": ws, "noise": ws}

    def create_grid(self, resolution=100, smoothness=1.0, components=None,
                    n_neighbors=24, drift_order=1, clip_to_hull=True):
        """
        Create the gridded surface.

        Parameters
        ----------
        resolution : int or (nx, ny)
        smoothness : float (0 to 1)
            0 = straight best-fit plane, 1 = honours all points.
            In between: local drift (1/3), + long-range (2/3). See smoothness_weights().
        components : iterable of {"drift", "long", "short", "noise"}, optional
            If given, overrides smoothness and sums exactly these components.
        n_neighbors : int
            Points in each moving neighbourhood (drift is re-fitted per neighbourhood).
        drift_order : 0, 1 or 2
            Local drift polynomial order (0 = local mean, 1 = local plane, 2 = quadratic).
        clip_to_hull : bool
            If True (default), nodes outside the convex hull of the points are NaN.

        Returns
        -------
        xi, yi, zi : 2D arrays. All components are also in self.components,
        kriging standard deviation in self.variance (variance, not std).
        """
        if components is None:
            weights = self.smoothness_weights(smoothness)
        else:
            bad = set(components) - set(self.COMPONENTS)
            if bad:
                raise ValueError(f"Unknown components: {bad}")
            weights = {c: float(c in components) for c in self.COMPONENTS}
            weights["plane"] = 0.0
        nx, ny = (resolution, resolution) if isinstance(resolution, int) else resolution
        xi = np.linspace(self.x.min(), self.x.max(), nx)
        yi = np.linspace(self.y.min(), self.y.max(), ny)
        xg, yg = np.meshgrid(xi, yi)

        nodes = np.c_[xg.ravel(), yg.ravel()]
        if clip_to_hull:
            inside = Delaunay(self.xy).find_simplex(nodes) >= 0
        else:
            inside = np.ones(len(nodes), dtype=bool)
        est, kvar = self._krige(nodes[inside], n_neighbors, drift_order)

        def to_grid(v):
            full = np.full(len(nodes), np.nan)
            full[inside] = v
            return full.reshape(xg.shape)

        self.components = {c: to_grid(v) for c, v in est.items()}
        self.variance = to_grid(kvar)
        a, b, c = self.fit_plane()
        self.components["plane"] = to_grid(a * nodes[inside, 0] + b * nodes[inside, 1] + c)
        zi = sum(w * self.components[k] for k, w in weights.items() if w)
        return xg, yg, zi

    def cross_validate(self, n_neighbors=24, drift_order=1):
        """Leave-one-out cross-validation. Returns errors (estimate - true), noise filtered."""
        errs = np.empty(len(self.z))
        full = (self.x, self.y, self.z)
        model = self.model or self.fit_variogram()
        for i in range(len(self.z)):
            keep = np.arange(len(self.z)) != i
            g = SurfaceGridder(full[0][keep], full[1][keep], full[2][keep])
            g.model = model
            est, _ = g._krige(self.xy[i:i + 1], n_neighbors, drift_order)
            errs[i] = est["drift"][0] + est["long"][0] + est["short"][0] - self.z[i]
        return errs

    # ------------------------------------------------------------------ plots
    def plot_surface(self, xi, yi, zi, show_points=True, title="Gridded Surface"):
        fig = plt.figure(figsize=(12, 5))
        ax1 = fig.add_subplot(121, projection="3d")
        surf = ax1.plot_surface(xi, yi, zi, cmap="terrain", alpha=0.8,
                                edgecolor="none", linewidth=0, antialiased=True)
        if show_points:
            ax1.scatter(self.x, self.y, self.z, c="red", s=20, depthshade=False)
        ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z (Elevation)")
        ax1.set_title(title)
        fig.colorbar(surf, ax=ax1, shrink=0.5)

        ax2 = fig.add_subplot(122)
        cf = ax2.contourf(xi, yi, zi, levels=15, cmap="terrain")
        if show_points:
            ax2.scatter(self.x, self.y, c="red", s=20, zorder=5)
        ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_title("Contour Map")
        ax2.set_aspect("equal")
        fig.colorbar(cf, ax=ax2)
        plt.tight_layout()
        return fig

    def plot_components(self, xi, yi):
        """Map of each factorial component plus kriging standard deviation."""
        if self.components is None:
            raise RuntimeError("Run create_grid first.")
        panels = [("drift", self.components["drift"]),
                  ("long-range", self.components["long"]),
                  ("short-range", self.components["short"]),
                  ("kriging std", np.sqrt(self.variance))]
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
        for ax, (name, v) in zip(axes, panels):
            cmap = "viridis" if name == "kriging std" else ("terrain" if name == "drift" else "RdBu_r")
            cf = ax.contourf(xi, yi, v, levels=15, cmap=cmap)
            ax.scatter(self.x, self.y, c="k", s=6)
            ax.set_title(name); ax.set_aspect("equal")
            fig.colorbar(cf, ax=ax, shrink=0.8)
        plt.tight_layout()
        return fig

    def plot_variogram(self):
        if self.experimental is None or self.model is None:
            self.fit_variogram()
        lag, gam, cnt = self.experimental
        h = np.linspace(0, lag.max() * 1.1, 200)
        m = self.model
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(lag, gam, c="k", s=np.clip(cnt / cnt.max() * 60, 8, 60), label="experimental")
        ax.plot(h, _model_gamma(h, m["nugget"], m["c1"], m["a1"], m["c2"], m["a2"]),
                label=(f"nug={m['nugget']:.2f}  short: c={m['c1']:.2f} a={m['a1']:.1f}  "
                       f"long: c={m['c2']:.2f} a={m['a2']:.1f}"))
        ax.set_xlabel("lag"); ax.set_ylabel("semivariance"); ax.legend(fontsize=8)
        plt.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Grid export: XYZ text, ZMap+, CPS-3
# ---------------------------------------------------------------------------
NULL = 1.0e30


def _top_down_columns(zi):
    """Values column by column (west to east), each column north to south."""
    return zi[::-1, :].T.ravel()


def write_xyz(path, xi, yi, zi, comment=""):
    """XYZ text of all non-blank nodes."""
    m = ~np.isnan(zi)
    np.savetxt(path, np.c_[xi[m], yi[m], zi[m]], fmt="%.3f", header=f"x y z  {comment}".strip())


def write_zmap(path, xi, yi, zi, name="GEOGRID", comment=""):
    """ZMap+ ASCII grid (blank nodes = 1e30)."""
    ny, nx = zi.shape
    vals = np.nan_to_num(_top_down_columns(zi), nan=NULL)
    with open(path, "w") as f:
        f.write(f"! {comment}\n" if comment else "")
        f.write(f"@{name} HEADER, GRID, 5\n")
        f.write(f"15, {NULL:.1E}, , 4, 1\n")
        f.write(f"{ny}, {nx}, {xi[0, 0]:.4f}, {xi[0, -1]:.4f}, {yi[0, 0]:.4f}, {yi[-1, 0]:.4f}\n")
        f.write("0.0, 0.0, 0.0\n@\n")
        for c in range(nx):   # ZMap+: each column starts on a new line
            col = vals[c * ny:(c + 1) * ny]
            for i in range(0, ny, 5):
                f.write("".join(f"{v:15.4f}" if v != NULL else f"{NULL:15.4E}"
                                for v in col[i:i + 5]) + "\n")


def write_cps3(path, xi, yi, zi, name="GEOGRID"):
    """CPS-3 ASCII grid (blank nodes = 1e30)."""
    ny, nx = zi.shape
    dx = (xi[0, -1] - xi[0, 0]) / (nx - 1)
    dy = (yi[-1, 0] - yi[0, 0]) / (ny - 1)
    vals = np.nan_to_num(_top_down_columns(zi), nan=NULL)
    with open(path, "w") as f:
        f.write(f"FSASCI 0 1 COMPUTED 0 {NULL:.6E}\n")
        f.write("FSATTR 0 0\n")
        f.write(f"FSLIMI {xi[0, 0]:.4f} {xi[0, -1]:.4f} {yi[0, 0]:.4f} {yi[-1, 0]:.4f} "
                f"{np.nanmin(zi):.4f} {np.nanmax(zi):.4f}\n")
        f.write(f"FSNROW {ny} {nx}\n")
        f.write(f"FSXINC {dx:.6f} {dy:.6f}\n")
        f.write(f"->{name}\n")
        for i in range(0, len(vals), 5):
            f.write(" ".join(f"{v:.6E}" for v in vals[i:i + 5]) + "\n")


EXPORTERS = {"XYZ text": (".xyz", write_xyz), "ZMap+": (".zmap", write_zmap),
             "CPS-3": (".cps3", write_cps3)}


# ---------------------------------------------------------------------------
# Example on synthetic horizon data
# ---------------------------------------------------------------------------
def synthetic_horizon(n_points=300, noise=1.0, seed=42):
    """Dipping plane + regional undulation + local bumps + noise. Returns x, y, z, truth()."""
    rng = np.random.default_rng(seed)

    def truth(x, y):
        return (50 + 0.5 * x - 0.3 * y
                + 6 * np.sin(x / 25) * np.cos(y / 30)
                + 2 * np.sin(x / 5) * np.sin(y / 6))

    x = rng.uniform(0, 100, n_points)
    y = rng.uniform(0, 100, n_points)
    z = truth(x, y) + rng.normal(0, noise, n_points)
    return x, y, z, truth


if __name__ == "__main__":
    x, y, z, truth = synthetic_horizon()
    g = SurfaceGridder(x, y, z)
    print("Fitted variogram:", {k: round(v, 3) for k, v in g.fit_variogram().items()})

    for smooth in (0.0, 0.33, 0.67, 1.0):
        xi, yi, zi = g.create_grid(resolution=100, smoothness=smooth)
        rmse = np.sqrt(np.mean((zi - truth(xi, yi)) ** 2))
        print(f"smoothness={smooth}: grid RMSE vs truth {rmse:.3f}")
        g.plot_surface(xi, yi, zi, title=f"Factorial kriging (smoothness={smooth})")
    cv = g.cross_validate()
    print(f"LOO cross-validation RMSE: {np.sqrt(np.mean(cv ** 2)):.3f}")

    g.plot_variogram()
    g.plot_components(xi, yi)
    plt.show()
