# GeoGrid

Grids scattered X Y Z surface points (e.g. seismic horizon picks) using non-stationary factorial kriging.

The model is local drift (refitted in each moving neighbourhood) + long-range + short-range + noise, with the variogram fitted automatically.

- **Smoothness**: 0 = straight best-fit plane, 1 = honours all points.
- Grid nodes outside the convex hull of the points are left blank.

## Use
Download `GeoGrid.exe` from the latest successful **Build Windows exe** run (Actions tab → run → Artifacts).
Open a points file (whitespace or comma text, columns X Y Z, extra columns ignored), set smoothness, press **Grid**, choose an output format (XYZ text, ZMap+ or CPS-3) and press **Save grid**.

## Run from source
```
pip install -r requirements.txt
python geogrid_gui.py
```
