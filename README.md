# animations

Mathematical and high-dimensional visual explorations built with [Manim Community Edition](https://www.manim.community/).

## Quick Start

After setup (`.venv` on `PATH`, or `source .venv/bin/activate`):

```bash
# Full 4-act high-dimensional information spheres visualization (720p30)
PYTHONPATH=. manim -qm scenes/high_dim_info_spheres.py HighDimInfoSpaces

# Fast 480p15 draft preview
PYTHONPATH=. manim -ql scenes/high_dim_info_spheres.py HighDimInfoSpaces

# High-definition 1080p60 render
PYTHONPATH=. manim -qh scenes/high_dim_info_spheres.py HighDimInfoSpaces
```

### Individual Acts (Fast Iteration)

```bash
PYTHONPATH=. manim -ql scenes/high_dim_info_spheres.py Act1_MatrixToRandom3D
PYTHONPATH=. manim -ql scenes/high_dim_info_spheres.py Act2_Outside3DSpaces
PYTHONPATH=. manim -ql scenes/high_dim_info_spheres.py Act3_FractalSphereZoom
PYTHONPATH=. manim -ql scenes/high_dim_info_spheres.py Act4_FourDInformationRotation
```

## Project Structure

- `scenes/geometry.py` — 3D structured grids, organic clouds, randomized weighted graphs, 3D Bezier bridges, and 4D rotation/projection math.
- `scenes/high_dim_info_spheres.py` — 4-act Manim animation exploring information flowing from rigid matrix grids into randomized 3D webs, neighboring high-dimensional spaces, fractal spheres-within-spheres, and rotating 4D networks.
