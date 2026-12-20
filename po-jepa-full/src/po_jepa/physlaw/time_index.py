"""time_index_protocol (spec v1.0 §3.8), shared by every gate, readout and test piece of the law-audit systems.

- Frame I_t shows the state at tick t, t = 0..H (pair-encoded systems also have I_{-1}); action u_t acts on [t, t+1).
- One feature step per tick (V-JEPA 2's native two-frames-per-token time compression is not used):
  dup:  z_t = E(I_t, I_t);  pair: z_t = E(I_{t-1}, I_t). z_t only contains frames up to t.
- Context at start t0: feature steps z_{t0-K} .. z_{t0} (K + 1 steps) and actions u_{t0-K} .. u_{t0-1} (K transitions), K = 8.
  "K = 8" means 8 transitions = "8 frames before the start plus the start", never "8 frames in total".
- Raw frames of the context: dup I_{t0-K} .. I_{t0} (K + 1 frames); pair I_{t0-K-1} .. I_{t0} (K + 2 frames), the extra frame only
  observes the velocity of s_{t0-K} and u_{t0-K-1} is not given. Any other count is an error.
- Prediction target of length T: z_{t0+1} .. z_{t0+T} given u_{t0} .. u_{t0+T-1}; windows need t0 >= K and t0 + T <= H.
- fps = 8 pieces step half a tick (dt = 0.5 tick recorded per step); dup / pair partner frames are the adjacent half-tick frame;
  actions are piecewise constant on the physical time axis (a half-tick step uses the u of its tick); durations stay in ticks
  (T ticks = 2T steps).
"""
from dataclasses import dataclass

import numpy as np

K_CONTEXT = 8
SCAN_STARTS = (8, 12, 16, 20, 24)          # matched-rollout starts of the I1b / I4 / PRAND scans
EXAM_STARTS = SCAN_STARTS                  # registered test starts of law datasets (datasets.test_start_ticks), all >= K
ENCODINGS = ("dup", "pair")
FPS = (4, 8)


@dataclass(frozen=True)
class TimeIndex:
    encoding: str
    horizon: int = 32
    K: int = K_CONTEXT
    fps: int = 4

    def __post_init__(self):
        if self.encoding not in ENCODINGS:
            raise ValueError(f"encoding must be one of {ENCODINGS}")
        if type(self.horizon) is not int or self.horizon not in (32, 64, 128):
            raise ValueError("horizon must be 32, 64 or 128")
        if type(self.K) is not int or not 1 <= self.K < self.horizon:
            raise ValueError("K must be an int in [1, horizon)")
        if self.fps not in FPS:
            raise ValueError(f"fps must be one of {FPS}")

    @property
    def step(self) -> float:
        """Physical duration of one feature step, in ticks (1 at fps 4, 0.5 at fps 8)."""
        return 4./self.fps

    @property
    def steps_per_tick(self) -> int:
        return self.fps//4

    # —— frames and feature steps (integer step index s; time = s * step ticks) ——
    def frame_steps(self) -> np.ndarray:
        """Step indices of the drawn frames: pair -1..N, dup 0..N (N = horizon * steps_per_tick)."""
        n = self.horizon*self.steps_per_tick
        return np.arange(-1 if self.encoding == "pair" else 0, n+1)

    def feature_frames(self, s: int) -> tuple[int, int]:
        """Raw frames (step indices) of feature step s: dup (s, s), pair (s - 1, s)."""
        n = self.horizon*self.steps_per_tick
        if type(s) is not int or not 0 <= s <= n:
            raise ValueError(f"feature step must be in [0, {n}]")
        return (s, s) if self.encoding == "dup" else (s-1, s)

    def action_of_step(self, s: int) -> int:
        """Tick whose action acts on step [s, s+1)."""
        return s//self.steps_per_tick

    # —— windows (t0 and T in ticks) ——
    def check_window(self, t0: int, T: int) -> None:
        if type(t0) is not int or type(T) is not int or T < 1:
            raise ValueError("t0 and T must be ints, T >= 1")
        if t0 < self.K:
            raise ValueError(f"start t0={t0} < K={self.K}: the context would reach before tick 0")
        if t0+T > self.horizon:
            raise ValueError(f"window [{t0}, {t0+T}] runs past the horizon {self.horizon}")

    def context_feature_steps(self, t0: int) -> tuple[int, ...]:
        if type(t0) is not int or not self.K <= t0 <= self.horizon:
            raise ValueError(f"start t0={t0!r} must be an int in [K={self.K}, horizon={self.horizon}]")
        m = self.steps_per_tick
        return tuple(range((t0-self.K)*m, t0*m+1))

    def context_raw_frames(self, t0: int) -> tuple[int, ...]:
        """Raw frame step indices of the context: dup K+1 (x steps_per_tick) frames, pair one more frame in front."""
        steps = self.context_feature_steps(t0)
        return ((steps[0]-1,) if self.encoding == "pair" else ())+steps

    def context_actions(self, t0: int) -> tuple[int, ...]:
        """Ticks of the context actions u_{t0-K} .. u_{t0-1} (K transitions)."""
        self.context_feature_steps(t0)
        return tuple(range(t0-self.K, t0))

    def target_steps(self, t0: int, T: int) -> tuple[int, ...]:
        self.check_window(t0, T)
        m = self.steps_per_tick
        return tuple(range(t0*m+1, (t0+T)*m+1))

    def target_actions(self, t0: int, T: int) -> tuple[int, ...]:
        self.check_window(t0, T)
        return tuple(range(t0, t0+T))

    def assert_context_frames(self, t0: int, frames) -> None:
        """The P1 assertion: a context must use exactly the protocol's raw frames, in order (one frame more or less is an error)."""
        expected = self.context_raw_frames(t0)
        got = tuple(int(f) for f in frames)
        if got != expected:
            raise AssertionError(f"context frames for t0={t0} ({self.encoding}) must be {expected}, got {got} "
                                 f"({len(got)} frames, expected {len(expected)})")

    def assert_exam_start(self, t0: int) -> None:
        if type(t0) is not int or t0 < self.K:
            raise AssertionError(f"registered start t0={t0} must be >= K={self.K}")

    def table(self) -> list[dict]:
        """time_index(id): one row per feature step: step, time (ticks), dt (ticks), raw frames, action tick."""
        rows = []
        for s in range(0, self.horizon*self.steps_per_tick+1):
            a, b = self.feature_frames(s)
            rows.append({"step": s, "time_ticks": s*self.step, "dt_ticks": self.step,
                         "frames": (a, b), "action_tick": self.action_of_step(s) if s < self.horizon*self.steps_per_tick else None})
        return rows


# Per-system protocol (spec v1.2, Jerry 2026-12-16: "the new dataset is watched for 8 seconds"): main trajectory length L,
# registered context length K and the registered / scan starts of one system. Local shim of DSET2 (M3 only) with the names
# agreed with the P1 thread; the shared change (M1, M2 and the per-entry TimeIndex) is a separate segment and must keep them.
# A system that is not listed keeps the v1.0 protocol (L = 32, K = 8, starts 8 .. 24).
# "spec" is the version a dataset string of the system must carry (core.spec_version): the cache checks knob strings, not
# frame content, and the re-aimed M3 trajectories differ from the spec=1 ones from the first frame on.
# v1.4 window structure (schedule.HORIZON, schedule.CONTEXT, schedule.STARTS): every spec=4 dataset string (core.V14_SPEC).
V14_PROTOCOL = {"horizon": 64, "K": 32, "starts": (32, 38, 44, 50, 56), "spec": 4}
PROTOCOLS = {"unequal_collisions": {"horizon": 64, "K": 32, "starts": (32, 38, 44, 50, 56), "spec": 2},
             # v1.4 V14-split scenes (physlaw.textbook_m2) and V14-new scenes (physlaw.textbook_scenes): the v1.3 window
             # structure (schedule.STARTS, CONTEXT); spec 4 = v1.4 (the V14-new rows added at registration, V14-integ)
             **{name: dict(V14_PROTOCOL)
                for name in ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks",
                             "push_one_puck_of_many", "projectile", "spring_oscillator", "open_chain",
                             # V14-rotation (2026-12-19): spec 4 only
                             "fixed_axis_wheel", "rolling_incline")}}


def protocol_of(system: str | None = None, spec: int | None = None) -> dict | None:
    """The protocol row of a system under a dataset spec: spec 4 (v1.4) -> V14_PROTOCOL for every system (M1, M3 included);
    otherwise PROTOCOLS[system] (None: the v1.0 protocol, L = 32, K = 8, starts 8 .. 24)."""
    if spec == V14_PROTOCOL["spec"]:
        return V14_PROTOCOL
    return PROTOCOLS.get(system)


def horizon_of(system: str | None = None, spec: int | None = None) -> int:
    p = protocol_of(system, spec)
    return p["horizon"] if p else 32


def context_length(system: str | None = None, spec: int | None = None) -> int:
    """Registered context length K of a system, in transitions (pair encoding: K + 2 raw frames)."""
    p = protocol_of(system, spec)
    return p["K"] if p else K_CONTEXT


def scan_starts(system: str | None = None, spec: int | None = None) -> tuple[int, ...]:
    """The five scan = registered starts of a system (all >= K, and t0 + 8 <= L)."""
    p = protocol_of(system, spec)
    return p["starts"] if p else SCAN_STARTS


def registered_starts(trajectory_id: int, system: str | None = None, spec: int | None = None) -> tuple[int, int]:
    """The two registered starts of a law-system id: S[i % 5] and S[(i + 2) % 5], sorted (i = id, S = scan_starts(system); the
    test block starts at 1800 = 0 mod 5, so this is datasets.test_start_ticks for test ids). The scanners use the same rotation
    for every id, and M3 aims its first collision with it (physlaw.collisions.anchor_window)."""
    if type(trajectory_id) is not int or trajectory_id < 0:
        raise ValueError("trajectory_id must be a non-negative int")
    s = scan_starts(system, spec)
    return tuple(sorted((s[trajectory_id % 5], s[(trajectory_id+2) % 5])))


def earliest_window_velocity_check(positions: np.ndarray, K: int = K_CONTEXT) -> dict:
    """P1 check of the earliest legal window (spec §3.8): with pair encoding the window t0 = K uses I_{-1} to observe the
    velocity of s_0. positions [N, F, ...] with F = H + 2 frames (index f = tick f-1). Returns the interval-average speeds
    x_0 - x_{-1} (prehistory) and x_t - x_{t-1} for t = 1..K (later windows), and a two-sample KS distance between them."""
    p = np.asarray(positions, dtype=np.float64)
    first = np.linalg.norm(p[:, 1]-p[:, 0], axis=-1).ravel()
    later = np.linalg.norm(p[:, 2:K+2]-p[:, 1:K+1], axis=-1).ravel()
    from .certify import ks_two_sample
    return {"prehistory_speed_median": float(np.median(first)), "later_speed_median": float(np.median(later)),
            "ks_distance": ks_two_sample(first, later), "n_first": int(first.size), "n_later": int(later.size)}
