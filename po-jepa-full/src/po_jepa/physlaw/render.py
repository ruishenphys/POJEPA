"""Resolution-independent vector rendering for the law-audit systems (spec v1.0 §3.4).

Primitives are analytic (anti-aliased discs, rings, line segments, zigzag springs) evaluated at the output pixel centres, so the
same states give 192 / 224 / 256 / 384 frames directly (224 = 16 x 16 DINOv2 patches without rescaling). World coordinates are
canvas pixels with y up (column = x, row = 256 - y). Anti-aliasing ramps linearly over one output pixel.
Colours are absolute (no per-frame or per-trajectory normalisation). Only physically observable things are drawn; mass,
charge, damping, the action and every hidden coefficient never are.
"""
import numpy as np

CANVAS = 256.
RESOLUTIONS = (192, 224, 256, 384)
BACKGROUND = np.array([24., 28., 32.])
GRID = np.array([36., 40., 44.])
GRID_STEP = 32.
SPRING_COLOR = np.array([150., 152., 160.])
MARKER_COLOR = np.array([245., 245., 245.])


class Canvas:
    """Float64 RGB images [L, R, R, 3] on the 256 x 256 world canvas."""

    def __init__(self, frames: int, resolution: int = 256, background: str = "grid"):
        if resolution not in RESOLUTIONS:
            raise ValueError(f"resolution must be one of {RESOLUTIONS}")
        self.R = resolution
        self.s = CANVAS/resolution                       # canvas pixels per output pixel
        self.aa = max(1., self.s)                         # anti-aliasing ramp width (canvas pixels)
        centers = (np.arange(resolution)+.5)*self.s
        self.x = centers                                  # world x of column j
        self.y = CANVAS-centers                           # world y of row i
        self.image = np.broadcast_to(self._background(background), (frames, resolution, resolution, 3)).copy()

    def _background(self, kind):
        if kind == "plain":
            return np.broadcast_to(BACKGROUND, (self.R, self.R, 3)).astype(np.float64)
        if kind != "grid":
            raise ValueError("background must be grid or plain (P7 chooses the final background)")
        # exact area coverage of the 1-canvas-pixel grid lines [32k, 32k+1) along each axis (R = 256 gives the v6 raster grid)
        edges = np.arange(self.R+1)*self.s
        cover = np.zeros(self.R)
        for k in range(int(CANVAS//GRID_STEP)+1):
            a, b = k*GRID_STEP, k*GRID_STEP+1.
            cover += np.clip(np.minimum(edges[1:], b)-np.maximum(edges[:-1], a), 0., None)
        cover = np.clip(cover/self.s, 0., 1.)
        alpha = 1.-(1.-cover[:, None])*(1.-cover[None, :])
        return BACKGROUND+(GRID-BACKGROUND)*alpha[..., None]

    def _box(self, xmin, xmax, ymin, ymax):
        """Column and row slices covering a world-space box (plus the anti-aliasing margin)."""
        m = self.aa
        j0 = max(int(np.floor((xmin-m)/self.s)), 0); j1 = min(int(np.ceil((xmax+m)/self.s))+1, self.R)
        i0 = max(int(np.floor((CANVAS-ymax-m)/self.s)), 0); i1 = min(int(np.ceil((CANVAS-ymin+m)/self.s))+1, self.R)
        return slice(i0, i1), slice(j0, j1)

    def _blend(self, f, rows, cols, alpha, color):
        if alpha.size:
            sub = self.image[f, rows, cols]
            self.image[f, rows, cols] = sub+(np.asarray(color, dtype=np.float64)-sub)*alpha[..., None]

    def disc(self, f: int, center, radius: float, color) -> None:
        cx, cy = float(center[0]), float(center[1])
        rows, cols = self._box(cx-radius, cx+radius, cy-radius, cy+radius)
        X, Y = np.meshgrid(self.x[cols], self.y[rows])
        d = np.hypot(X-cx, Y-cy)
        self._blend(f, rows, cols, np.clip((radius-d)/self.aa+.5, 0., 1.), color)

    def ring(self, f: int, center, radius: float, half_width: float, color) -> None:
        cx, cy = float(center[0]), float(center[1])
        R = radius+half_width
        rows, cols = self._box(cx-R, cx+R, cy-R, cy+R)
        X, Y = np.meshgrid(self.x[cols], self.y[rows])
        d = np.abs(np.hypot(X-cx, Y-cy)-radius)
        self._blend(f, rows, cols, np.clip((half_width-d)/self.aa+.5, 0., 1.), color)

    def polyline(self, f: int, points, half_width: float, color) -> None:
        """Union of segments (coverage = max over segments, so joints are not darkened twice)."""
        p = np.asarray(points, dtype=np.float64)
        rows, cols = self._box(p[:, 0].min()-half_width, p[:, 0].max()+half_width,
                               p[:, 1].min()-half_width, p[:, 1].max()+half_width)
        X, Y = np.meshgrid(self.x[cols], self.y[rows])
        d = np.full(X.shape, np.inf)
        for a, b in zip(p[:-1], p[1:]):
            ab = b-a; L2 = float(ab@ab)
            t = np.zeros_like(X) if L2 == 0. else np.clip(((X-a[0])*ab[0]+(Y-a[1])*ab[1])/L2, 0., 1.)
            d = np.minimum(d, np.hypot(X-(a[0]+t*ab[0]), Y-(a[1]+t*ab[1])))
        self._blend(f, rows, cols, np.clip((half_width-d)/self.aa+.5, 0., 1.), color)

    def finish(self) -> np.ndarray:
        return np.rint(np.clip(self.image, 0., 255.)).astype(np.uint8)


def zigzag(a, b, inset: float, zigs: int = 8, amplitude: float = 4.) -> np.ndarray:
    """Spring polyline from a to b: straight ends of length `inset` (the disc radii), `zigs` teeth of fixed amplitude in between.
    The tooth count and amplitude are fixed, so the drawing carries the spring's length but never its stiffness."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    d = b-a; L = float(np.hypot(*d))
    if L < 1e-9:
        return np.stack((a, b))
    e = d/L; n = np.array([-e[1], e[0]])
    s0, s1 = min(inset, L/2), max(L-inset, L/2)
    ts = np.linspace(s0, s1, 2*zigs+1)
    offsets = np.zeros_like(ts); offsets[1:-1:2] = amplitude; offsets[2:-1:2] = -amplitude
    pts = a+ts[:, None]*e+offsets[:, None]*n
    return np.concatenate((a[None], pts, b[None]))
