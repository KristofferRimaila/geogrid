"""
GeoGrid GUI - pick a points file, set smoothness, preview, save grid.

Input : whitespace/comma text, columns X Y Z (extra columns ignored, '#' comments skipped).
Output: XYZ text, ZMap+ or CPS-3 (nodes outside the convex hull are blank/null)
"""

import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from geogrid_fk import SurfaceGridder, write_xyz, write_zmap, write_cps3


def load_points(path):
    rows = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.split("#")[0].replace(",", " ").split()
            if len(line) < 3:
                continue
            try:
                rows.append([float(v) for v in line[:3]])
            except ValueError:
                continue  # header line
    if len(rows) < 10:
        raise ValueError("Need at least 10 points with numeric X Y Z.")
    return np.array(rows)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("GeoGrid - factorial kriging")
        self.geometry("1100x750")
        self.gridder = None
        self.result = None
        self.points_path = None

        ctl = ttk.Frame(self, padding=8)
        ctl.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(ctl, text="Open points file...", command=self.open_file).pack(fill=tk.X)
        self.file_lbl = ttk.Label(ctl, text="No file loaded", wraplength=220)
        self.file_lbl.pack(fill=tk.X, pady=(4, 12))

        ttk.Label(ctl, text="Smoothness (0 = plane, 1 = honour points)").pack(anchor=tk.W)
        self.smooth = tk.DoubleVar(value=1.0)
        self.smooth_lbl = ttk.Label(ctl, text="1.00")
        ttk.Scale(ctl, from_=0.0, to=1.0, variable=self.smooth,
                  command=lambda v: self.smooth_lbl.config(text=f"{float(v):.2f}")).pack(fill=tk.X)
        self.smooth_lbl.pack(anchor=tk.E, pady=(0, 12))

        ttk.Label(ctl, text="Grid nodes along longest side").pack(anchor=tk.W)
        self.nodes = tk.IntVar(value=200)
        ttk.Spinbox(ctl, from_=20, to=2000, increment=10, textvariable=self.nodes).pack(fill=tk.X, pady=(0, 12))

        ttk.Label(ctl, text="Points per neighbourhood").pack(anchor=tk.W)
        self.nbrs = tk.IntVar(value=24)
        ttk.Spinbox(ctl, from_=6, to=200, increment=2, textvariable=self.nbrs).pack(fill=tk.X, pady=(0, 12))

        self.run_btn = ttk.Button(ctl, text="Grid", command=self.run, state=tk.DISABLED)
        self.run_btn.pack(fill=tk.X)
        ttk.Label(ctl, text="Output format").pack(anchor=tk.W, pady=(12, 0))
        self.fmt = tk.StringVar(value="XYZ text")
        ttk.Combobox(ctl, textvariable=self.fmt, state="readonly",
                     values=["XYZ text", "ZMap+", "CPS-3"]).pack(fill=tk.X)
        self.save_btn = ttk.Button(ctl, text="Save grid...", command=self.save, state=tk.DISABLED)
        self.save_btn.pack(fill=tk.X, pady=(6, 12))

        self.status = ttk.Label(ctl, text="", wraplength=220, foreground="#444")
        self.status.pack(fill=tk.X)

        right = ttk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(8, 6))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        NavigationToolbar2Tk(self.canvas, right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    def open_file(self):
        path = filedialog.askopenfilename(
            title="Open points (X Y Z)", filetypes=[("Text", "*.txt *.xyz *.csv *.dat"), ("All", "*.*")])
        if path:
            self.load(path)

    def load(self, path):
        try:
            d = load_points(path)
        except Exception as e:
            messagebox.showerror("GeoGrid", f"Could not read file:\n{e}")
            return
        self.points_path = path
        self.gridder = SurfaceGridder(d[:, 0], d[:, 1], d[:, 2])
        self.result = None
        self.save_btn.config(state=tk.DISABLED)
        self.file_lbl.config(text=f"{path.split('/')[-1].split(chr(92))[-1]}\n{len(d)} points")
        self.ax.clear()
        sc = self.ax.scatter(d[:, 0], d[:, 1], c=d[:, 2], s=6, cmap="terrain")
        self.ax.set_aspect("equal"); self.ax.set_title("Input points")
        self.canvas.draw()
        self.run_btn.config(state=tk.NORMAL)
        self.status.config(text="Loaded. Press Grid.")

    def run(self):
        self.run_btn.config(state=tk.DISABLED)
        self.status.config(text="Gridding...")
        s, n, k = self.smooth.get(), self.nodes.get(), self.nbrs.get()
        threading.Thread(target=self._work, args=(s, n, k), daemon=True).start()

    def _work(self, s, n, k):
        try:
            g = self.gridder
            if g.model is None:
                g.fit_variogram()
            ex, ey = np.ptp(g.x), np.ptp(g.y)
            nx, ny = (n, max(2, round(n * ey / ex))) if ex >= ey else (max(2, round(n * ex / ey)), n)
            xi, yi, zi = g.create_grid((nx, ny), smoothness=s, n_neighbors=k)
            self.result = (xi, yi, zi, s)
            self.after(0, self._show)
        except Exception as e:
            self.after(0, lambda: (messagebox.showerror("GeoGrid", str(e)),
                                   self.run_btn.config(state=tk.NORMAL)))

    def _show(self):
        xi, yi, zi, s = self.result
        g = self.gridder
        self.fig.clf()
        self.ax = self.fig.add_subplot(111)
        cf = self.ax.contourf(xi, yi, zi, levels=20, cmap="terrain")
        self.ax.scatter(g.x, g.y, c="k", s=2)
        self.ax.set_aspect("equal"); self.ax.set_title(f"Gridded surface (smoothness={s:.2f})")
        self.fig.colorbar(cf, ax=self.ax)
        self.canvas.draw()
        self.run_btn.config(state=tk.NORMAL)
        self.save_btn.config(state=tk.NORMAL)
        self.status.config(text=f"Done: {zi.shape[1]} x {zi.shape[0]} nodes, "
                                f"Z {np.nanmin(zi):.1f} to {np.nanmax(zi):.1f}")

    def save(self):
        if self.result is None:
            return
        fmt = self.fmt.get()
        ext = {"XYZ text": ".xyz", "ZMap+": ".zmap", "CPS-3": ".cps3"}[fmt]
        path = filedialog.asksaveasfilename(title=f"Save grid ({fmt})", defaultextension=ext,
                                            filetypes=[(fmt, f"*{ext} *.txt *.dat"), ("All", "*.*")])
        if not path:
            return
        self.write(path, fmt)

    def write(self, path, fmt):
        xi, yi, zi, s = self.result
        note = f"GeoGrid factorial kriging, smoothness={s:.2f}"
        if fmt == "ZMap+":
            write_zmap(path, xi, yi, zi, comment=note)
        elif fmt == "CPS-3":
            write_cps3(path, xi, yi, zi)
        else:
            write_xyz(path, xi, yi, zi, comment=note)
        self.status.config(text=f"Saved {fmt}: {path}")


def selftest(out_path):
    """Headless-ish check used by the build: grid synthetic points, write a report."""
    import os, tempfile
    from geogrid_fk import synthetic_horizon
    x, y, z, _ = synthetic_horizon(200)
    tmp = tempfile.mkdtemp()
    pts = os.path.join(tmp, "pts.txt")
    np.savetxt(pts, np.c_[x, y, z])
    app = App()
    app.load(pts)
    app._work(0.5, 80, 24)
    app.update()
    xi, yi, zi, s = app.result
    for fmt in ("XYZ text", "ZMap+", "CPS-3"):
        app.write(os.path.join(tmp, "g_" + fmt[:3]), fmt)
    with open(out_path, "w") as f:
        f.write(f"OK grid {zi.shape} nan={np.isnan(zi).mean():.3f} "
                f"zmin={np.nanmin(zi):.2f} zmax={np.nanmax(zi):.2f}\n")
    app.destroy()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
    else:
        App().mainloop()
