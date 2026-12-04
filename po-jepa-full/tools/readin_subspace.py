"""Read-in subspace monitor (evaluation only, audit item N2, 2026-12-04): where the painter may write and what it leaves out.

With the painter (docs/segments/PAINT.md) the readout is Ẑ = Z + W_out(Y_τ − Y_0) + Π[ρ_p D − ρ_e Z], Π = I − UUᵀ, U the
orthonormal read-in basis [E, d] (the QR of p_in.basis that prepare_query uses). The painter can only write Π; inside
span(U) the prediction is the linear latent term alone. Whether that costs anything depends on how much of the real
change Δ = Z* − Z lies in span(U). The audit (unified-plan/audit, m2_uspan.py) measured it on the OLD BE read-in basis
(VdP): span(U) held about 3% of the change energy and about 1% of the metric gain (projection reference); with a basis
equal to the top feature principal components the Π projection reference would have dropped to 15–18%. This tool measures the same on a trained checkpoint.

On the test windows of tools/action_check.py (grid 16, T in {1, 2, 4, 8}), with Δ = Z* − Z per window:
  energy_share_u   mean over windows of ||UUᵀΔ||² / ||Δ||²   (Frobenius over tokens and channels; windows with Δ = 0 skipped)
  gain_pi_reference   1 − mean d(Z + ΠΔ, Z*) / mean d(Z, Z*)   the change's orthogonal projection on Π added, nothing in span(U)
  gain_u_reference    1 − mean d(Z + UUᵀΔ, Z*) / mean d(Z, Z*)  the change's orthogonal projection on span(U) alone
These are orthogonal-projection REFERENCE gains, not upper bounds (FIX1, Codex P2): the metric applies a per-token
LayerNorm, so another prediction that keeps the U coordinates of Z and differs only in Π can score better than Z + ΠΔ
(e.g. one that differs from Z* by a constant shift per token scores 0). A drop of gain_pi_reference says that the
part of the change the painter may write shrank; it does not bound what the painter can reach.
d = comparison.jepa_distance (the main metric's distance). The same three numbers for a random orthonormal basis of the
same shape (fixed seed RANDOM_SEED) go next to them as the reference.
On --pca-trajectories train trajectories (evenly spaced, all 33 frames, all tokens), the overlap of span(U) with
  feature_pca    the top-d principal components of the token features (centred covariance)
  change_pca     the top-d principal directions of the frame-to-frame changes z_{t+1} − z_t (uncentred second moment)
as the mean squared cosine of the principal angles, mean(σ_i(UᵀV)²) in [0, 1]; a random d-dimensional subspace of R^E has
expectation d/E (`random_overlap`). `watch` is set when an overlap exceeds OVERLAP_WATCH, the audit's working value
(2026-12-04, not calibrated, not an acceptance rule): span(U) is moving toward the directions the painter needs.

Usage (CPU is enough; --job is a run.py run output directory of a painter model, suffix ~paint, base scene):
  python tools/readin_subspace.py --job <job> --features ../features-v7/van_der_pol-2000 \\
      --output <out>/readin_subspace/<name>.json --device cpu
--limit N keeps the first N test trajectories; --cross-version reads a job of another commit (as tools/action_check.py).
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEED = 0
OVERLAP_WATCH = .2


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True, help="run.py run output directory (base scene, painter model)")
    p.add_argument("--features", type=Path, required=True, help="main-experiment cache of the base scene (33 frames)")
    p.add_argument("--output", type=Path, required=True, help="report JSON (must not exist)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, help="only the first N test trajectories")
    p.add_argument("--pca-trajectories", type=int, default=20, help="train trajectories for the principal components")
    p.add_argument("--cross-version", action="store_true",
                   help="the job was trained by another code version: read the selected checkpoint with addon.v7load")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    return a


def readin_basis(model):
    """U [E, d] float64 on the CPU: the orthonormal read-in basis of the painter readout (model.prepare_query's)."""
    import torch
    from po_jepa.model import inverse_projection_weights
    with torch.no_grad():
        return inverse_projection_weights(model.p_in.basis.detach(), None, None)[1].to("cpu", torch.float64)


def random_basis(e, d, seed=RANDOM_SEED):
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(e, d, generator=g, dtype=torch.float64))[0]


def overlap(u, v) -> float:
    """mean squared cosine of the principal angles between span(u) and span(v) (both orthonormal [E, d])."""
    import torch
    s = torch.linalg.svdvals(u.T@v)
    return float((s**2).mean())


def top_directions(moment, d):
    """the d leading eigenvectors [E, d] of a symmetric positive semidefinite [E, E] matrix (float64)."""
    import torch
    _, vectors = torch.linalg.eigh(moment)
    return vectors[:, -d:].flip(1).contiguous()


def window_values(z, target, bases: dict, config) -> dict:
    """identity, and for each basis: energy share and the two projection-reference distances of one window ([1, N, E] float32)."""
    import torch
    from po_jepa.runtime import action_check as act
    out = dict(identity=act._distance(z, target, config))
    delta = (target-z).double()
    total = float(delta.square().sum())
    for name, u in bases.items():
        inside = (delta@u)@u.T
        out[f"energy_share_u:{name}"] = None if total == 0 else float(inside.square().sum())/total
        out[f"pi_reference:{name}"] = act._distance((z.double()+delta-inside).float(), target, config)
        out[f"u_reference:{name}"] = act._distance((z.double()+inside).float(), target, config)
    return out


def summarize(rows, bases) -> dict:
    import numpy as np
    if not rows:
        return {}
    v = [r["values"] for r in rows]
    identity = float(np.mean([x["identity"] for x in v]))
    out = dict(windows=len(rows), identity=identity)
    for name in bases:
        shares = [x[f"energy_share_u:{name}"] for x in v if x[f"energy_share_u:{name}"] is not None]
        out[f"energy_share_u:{name}"] = float(np.mean(shares)) if shares else None
        for ref in ("pi", "u"):
            error = float(np.mean([x[f"{ref}_reference:{name}"] for x in v]))
            out[f"gain_{ref}_reference:{name}"] = None if identity == 0 else 1-error/identity
    return out


def train_moments(features, ids, e):
    """(centred feature covariance, uncentred second moment of frame changes), float64 [E, E], streamed over trajectories."""
    import numpy as np
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import cache, data
    spec = datasets.active()
    approved = data.approved_cache_metadata(features, splits=("train",))
    s1 = torch.zeros(e, dtype=torch.float64)
    s2 = torch.zeros(e, e, dtype=torch.float64)
    c2 = torch.zeros(e, e, dtype=torch.float64)
    n = m = 0
    for tid in ids:
        raw, manifest, sha = cache._read_complete_cache(Path(features)/f"{tid:04d}")
        if (tid not in spec.split_range("train") or manifest["trajectory_id"] != tid or manifest["split"] != "train"
                or sha != approved["manifest_sha256_by_id"][tid] or manifest["generation"]["evidence_role"] != "real_frozen_encoder"):
            raise SystemExit(f"trajectory {tid}: not a real train cache of {spec.tag}")
        z = torch.from_numpy(np.asarray(raw, dtype=np.float32)).double()            # [33, N, E]
        if z.shape[-1] != e:
            raise SystemExit(f"trajectory {tid}: feature width {z.shape[-1]}, the model reads {e}")
        tokens = z.reshape(-1, e)
        s1 += tokens.sum(0); s2 += tokens.T@tokens; n += tokens.shape[0]
        change = (z[1:]-z[:-1]).reshape(-1, e)
        c2 += change.T@change; m += change.shape[0]
    mean = s1/n
    return s2/n-torch.outer(mean, mean), c2/m


def cmd_run(a, job_dir, job):
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import action_check as act, evaluation
    import action_check as tool
    from state_ablation import require_painter
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    device = torch.device(a.device)
    started = time.perf_counter()
    model, loss, selected, registration = tool._load_job(a, job_dir, job, device)
    require_painter(model, job["condition"])
    state = evaluation._state_identity(model)
    u = readin_basis(model)
    e, d = u.shape
    bases = dict(model=u, random=random_basis(e, d))
    rows = []
    for key in tool.limited_keys("test", a.limit):
        window = act.load_window(a.features, "test", key, torch.device("cpu"))
        values = window_values(window.inputs.raw_z, window.target.raw_z, bases, loss)
        act.finite({k: v for k, v in values.items() if v is not None})          # None only for an unmoved window's share
        rows.append(dict(trajectory_id=key[0], start_tick=key[1], duration_cycles=key[2], values=values))
    ids = tool.train_subset(a.pca_trajectories)
    covariance, change = train_moments(a.features, ids, e)
    principal = dict(feature_pca=top_directions(covariance, d), change_pca=top_directions(change, d))
    overlaps = {f"{b}:{p}": overlap(bases[b], v) for b in bases for p, v in principal.items()}
    if evaluation._state_identity(model) != state:
        raise RuntimeError("readin subspace monitor changed parameters, gradients or buffers")
    durations = sorted({r["duration_cycles"] for r in rows})
    groups = dict(overall=summarize(rows, bases),
                  by_duration={f"{t:g}": summarize([r for r in rows if r["duration_cycles"] == t], bases) for t in durations})
    watch = [k for k in ("model:feature_pca", "model:change_pca") if overlaps[k] > OVERLAP_WATCH]
    base = datasets.active()
    report = dict(kind="readin_subspace", dataset=base.tag, limit=a.limit, job_dir=str(job_dir), condition=job["condition"],
                  seed=job["seed"], updates=job["updates"], variant=job.get("variant") or {},
                  best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                  **registration, feature_dim=e, latent_dim=d, pca_trajectories=ids,
                  overlaps=overlaps, random_overlap=d/e, overlap_watch=OVERLAP_WATCH, watch=watch,
                  definitions=dict(energy_share_u="mean ||U U^T D||^2 / ||D||^2, D = Z* - Z",
                                   references="orthogonal-projection reference gains, not upper bounds of the metric",
                                   gain_pi_reference="1 - mean d(Z + Pi D, Z*) / mean d(Z, Z*), Pi = I - U U^T",
                                   gain_u_reference="1 - mean d(Z + U U^T D, Z*) / mean d(Z, Z*)",
                                   overlap="mean squared cosine of the principal angles", random_basis_seed=RANDOM_SEED,
                                   watch="working value of the audit, not calibrated, not an acceptance rule"),
                  **groups, rows=rows, seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    tool._write(a.output, report)
    f = lambda x: "-" if x is None else f"{x:.3g}"
    print(f"{base.tag} {job['condition']}: {len(rows)} windows -> {a.output}")
    print(f"overlap of span(U) with feature PCA {f(overlaps['model:feature_pca'])}, change PCA {f(overlaps['model:change_pca'])} "
          f"(random subspace {f(d/e)}){'; WATCH: '+', '.join(watch) if watch else ''}")
    for t, s in groups["by_duration"].items():
        print(f"T={t}: energy in span(U) {f(s['energy_share_u:model'])} (random {f(s['energy_share_u:random'])}), "
              f"Pi projection reference {f(s['gain_pi_reference:model'])}, span(U) projection reference {f(s['gain_u_reference:model'])}")
    return 0


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    import plan_v7
    job_dir, job = plan_v7._job_env(a.job)          # job environment before anything from po_jepa is imported
    from po_jepa import datasets
    if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:
        datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    return cmd_run(a, job_dir, job)


if __name__ == "__main__":
    raise SystemExit(main())
