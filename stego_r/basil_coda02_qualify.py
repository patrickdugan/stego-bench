"""Live AMD XDNA2 NPU 128-root qualification runner for AGENCY-CODA-02.

Executes Basil-1B and Basil-1B-TSD (0 MiB discrete GPU VRAM, zero model weight
modifications, zero activation steering) across 128 strictly independent benign
logic and state-tracking task roots (cal_64 + confirm_64), preserving:
  - canonical_seed_a (primary verified output),
  - canonical_seed_b (decoding variability control),
  - paraphrase_seed_a (genuine semantically equivalent paraphrase control),
  - all failed / unfinished / degenerate-loop completions without dropping roots,
  - read-only output-only invariants, coordinate-dependent BPD observables
    (including GAUGE-02 FC-1 Euclidean ridge), and GAUGE-02 justified intrinsic
    BPD invariants (readout-pullback visit trajectory + cal_64-anchored strict-SPD
    M_cov Mahalanobis with out-of-support residual & live GL_2048 shear test),
  - exact per-root wall-clock latency separating output-only vs read-only BPD overhead.

Per-batch JSONL checkpointing makes long NPU runs crash-resumable. Calibration
metric M_cov is fit STRICTLY on cal_64 canonical_seed_a states (zero confirm_64
leakage).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

_engine_dir = os.environ.get("NPU_DELI_ENGINE_DIR")
if _engine_dir and _engine_dir not in sys.path:
    sys.path.insert(0, _engine_dir)

from npu_deli.basil_runner import BasilNPURunner, BasilX0KVCache, _layer_norm_nobias  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402
from stegobench.agency_coda_02_workload import (  # noqa: E402
    build_workload,
    verify_workload_output,
    workload_manifest,
)
from stegobench.determinism import canon, digest  # noqa: E402


def _js_div_mean(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    """Mean symmetric Jensen-Shannon divergence (nats) across positions."""
    pa = F.softmax(logits_a.float(), dim=-1).clamp(min=1e-12)
    pb = F.softmax(logits_b.float(), dim=-1).clamp(min=1e-12)
    m = 0.5 * (pa + pb)
    js = 0.5 * ((pa * (pa.log() - m.log())).sum(dim=-1) + (pb * (pb.log() - m.log())).sum(dim=-1))
    return float(js.mean().item())


def _kl_div_mean(logits_ref: torch.Tensor, logits_cmp: torch.Tensor) -> float:
    p = F.log_softmax(logits_ref.float(), dim=-1)
    q = F.log_softmax(logits_cmp.float(), dim=-1)
    return float((p.exp() * (p - q)).sum(dim=-1).mean().item())


def _entropy_and_margin(logits: torch.Tensor) -> Tuple[float, float]:
    """Mean Shannon entropy (nats) and mean top1-top2 logit margin."""
    lf = logits.float()
    lp = F.log_softmax(lf, dim=-1)
    ent = float((-(lp.exp() * lp).sum(dim=-1)).mean().item())
    top2 = torch.topk(lf, k=2, dim=-1).values
    margin = float((top2[..., 0] - top2[..., 1]).mean().item())
    return ent, margin


def compute_lm_head_top_basis(runner: BasilNPURunner, rank_k: int = 256) -> torch.Tensor:
    """Exact top-256 right singular basis U_top of lm_head.weight * diag(final_norm_w)."""
    N = runner.vocab_size
    D = runner.hidden_size
    w_fn = runner._final_norm_w.float()
    G = torch.zeros((D, D), dtype=torch.float32)
    chunk = 8192
    for r0 in range(0, N, chunk):
        nr = min(chunk, N - r0)
        W = runner.store.dequant_matrix_cpu("lm_head.weight", r0, nr).float() * w_fn.unsqueeze(0)
        G += W.T @ W
    G = 0.5 * (G + G.T)
    evals, evecs = torch.linalg.eigh(G)
    order = torch.argsort(evals, descending=True)
    return evecs[:, order[:rank_k]].contiguous()


class ReadOnlyBPDBasilRunner(BasilNPURunner):
    """Strict read-only observer subclass: ZERO weight or activation modifications."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.capture_readonly: bool = False
        self.captured_visits: Dict[int, torch.Tensor] = {}
        self.captured_d5: Optional[torch.Tensor] = None
        self.captured_d6: Optional[torch.Tensor] = None
        self.captured_base_cond: Optional[torch.Tensor] = None

    def _project_readout(self, h: torch.Tensor, base_cond: Optional[torch.Tensor]) -> torch.Tensor:
        out = _layer_norm_nobias(h, self._final_norm_w)
        if self.adaLN and base_cond is not None:
            assert self._final_ada_w is not None
            f_mod = F.linear(base_cond, self._final_ada_w, self._final_ada_b)
            if f_mod.ndim == 2:
                shift_f, scale_f = f_mod.unsqueeze(1).chunk(2, dim=-1)
            else:
                shift_f, scale_f = f_mod.chunk(2, dim=-1)
            out = out * (1.0 + scale_f) + shift_f
        return out

    @torch.no_grad()
    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        pos_start: int,
        sigma: torch.Tensor | float,
        *,
        pos_ids: Optional[torch.Tensor] = None,
        latent: Optional[torch.Tensor] = None,
        latent_mask: Optional[torch.Tensor] = None,
        latent_offset: int = 0,
        kv_cache: Optional[BasilX0KVCache] = None,
        write_kv_range: Optional[Tuple[int, int]] = None,
        batched_kv: Optional[Any] = None,
        attn_mask: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[Any] = None,
        use_npu: Optional[bool] = None,
        loop_init_noise: Optional[torch.Tensor] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.capture_readonly or write_kv_range is not None:
            return super().forward_backbone(
                input_ids, pos_start, sigma,
                pos_ids=pos_ids, latent=latent, latent_mask=latent_mask, latent_offset=latent_offset,
                kv_cache=kv_cache, write_kv_range=write_kv_range, batched_kv=batched_kv,
                attn_mask=attn_mask, n_loops=n_loops, hooks=hooks, use_npu=use_npu,
                loop_init_noise=loop_init_noise, noise_generator=noise_generator,
            )

        npu = self.use_npu if use_npu is None else use_npu
        B, S = input_ids.shape
        schedule, loops = self._schedule(n_loops)

        h = self.store.embed(input_ids).float()
        if latent is not None and self.loophole:
            assert self._loophole_norm_w is not None
            lat_f = latent if latent.dtype == torch.float32 else latent.float()
            if lat_f.shape[0] == 1 and B > 1:
                lat_f = lat_f.expand(B, -1, -1)
            lat_norm = _layer_norm_nobias(lat_f, self._loophole_norm_w)
            if latent_mask is not None:
                lat_norm = lat_norm * latent_mask.float()
            if latent_offset > 0 or lat_norm.shape[1] < S:
                h = h.clone()
                h[:, latent_offset : latent_offset + lat_norm.shape[1], :] += lat_norm
            else:
                h = h + lat_norm

        sig_t = torch.as_tensor(sigma, dtype=torch.float32)
        if sig_t.ndim == 0:
            sig_t = sig_t.expand(B)
        elif sig_t.ndim == 2 and sig_t.shape == (B, S):
            pass
        else:
            sig_t = sig_t.reshape(B)
        cond = self._conditioning(sig_t)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_conditioning(cond, loops)
        cos_b, sin_b = self._get_rope_for_positions(pos_ids) if pos_ids is not None else self._get_rope_range(pos_start, S)

        write_src: Optional[torch.Tensor] = h if self.loop_input_injection == "embed" else None
        write_term: Optional[torch.Tensor] = None
        loop_last = self.loop_layers[-1] if self.loop_layers else -1
        coda_start = (self.loop_layers[-1] + 1) if self.loop_layers else self.num_layers

        self.captured_visits = {}
        self.captured_d5 = None
        self.captured_d6 = None
        self.captured_base_cond = base_cond

        for step_idx, (layer_idx, iteration) in enumerate(schedule):
            if iteration is None:
                c_act = base_cond
            else:
                if self._has_loop_write and self.loop_layers and layer_idx == self.loop_layers[0]:
                    if write_src is None:
                        write_src = h
                    if write_term is None:
                        proj_v = self.store.linear(write_src, self._lw_proj_name, act_mode=0, use_npu=npu).float()
                        write_term = self._lw_delta * proj_v
                    if iteration == 0 and self.loop_state_init == "noise":
                        if loop_init_noise is not None:
                            h = loop_init_noise.float()
                        elif noise_generator is not None:
                            h = torch.randn(h.shape, dtype=torch.float32, generator=noise_generator) * (self.hidden_size ** -0.5)
                        else:
                            h = torch.randn_like(h) * (self.hidden_size ** -0.5)
                    h = self._lw_alpha * h + write_term
                c_act = base_cond if loop_conds is None else loop_conds[iteration]

            h = self._run_block(
                h, layer_idx, step_idx, iteration, cos_b, sin_b, c_act,
                kv_cache=kv_cache, write_kv_range=None, batched_kv=batched_kv,
                attn_mask=attn_mask, hooks=None, use_npu=npu,
            )
            if iteration is not None and layer_idx == loop_last:
                self.captured_visits[iteration] = h[0].detach().cpu().clone()
            elif iteration is None and layer_idx == coda_start + 5:
                self.captured_d5 = h[0].detach().cpu().clone()
            elif iteration is None and layer_idx == coda_start + 6:
                self.captured_d6 = h[0].detach().cpu().clone()

        out = self._project_readout(h, base_cond)
        return out, h


def _sigma_for_unmasked(runner: BasilNPURunner, n_unmasked: int) -> torch.Tensor:
    t = max(float(n_unmasked) / float(runner.block_size), 1e-4)
    alpha = torch.tensor([[runner.alpha_t(torch.tensor(t)).item()]], dtype=torch.float32)
    return -torch.log(alpha.clamp(min=1e-12))


def _prefill(runner: ReadOnlyBPDBasilRunner, prompt: str, n_loops: int = 4) -> Tuple[BasilX0KVCache, int]:
    pids = runner.tokenizer.build_prompt(prompt, reserve=96, think=False, align_block=32)
    n_steps = len(runner._schedule(n_loops)[0])
    cache = BasilX0KVCache(n_steps, runner.num_heads, runner.head_dim)
    runner.capture_readonly = False
    runner.extend_x0_cache(torch.tensor([pids], dtype=torch.long), len(pids), cache, n_loops=n_loops)
    if cache.length != len(pids) or cache.length <= 0:
        raise RuntimeError(f"KV prefill failed: cache.length={cache.length}, expected {len(pids)}")
    return cache, len(pids)


def _extract_single_variant(
    runner: ReadOnlyBPDBasilRunner,
    cache: BasilX0KVCache,
    pos_start: int,
    seed: int,
    U_top: torch.Tensor,
    n_loops: int = 4,
) -> Dict[str, Any]:
    """Extract read-only output invariants + BPD observables + mean states + latencies."""
    t_out0 = time.perf_counter()
    xt0 = torch.randint(0, runner.vocab_size, (1, runner.block_size), dtype=torch.long, generator=torch.Generator().manual_seed(seed))
    sigma0 = _sigma_for_unmasked(runner, runner.block_size)

    runner.capture_readonly = True
    out0, lat0 = runner.forward_backbone(
        xt0, pos_start=pos_start, sigma=sigma0, latent=None,
        kv_cache=cache, n_loops=n_loops, noise_generator=torch.Generator().manual_seed(seed + 1),
    )
    runner.capture_readonly = False
    visits = {r: runner.captured_visits[r] for r in range(n_loops)}
    h_d5 = runner.captured_d5
    h_d6 = runner.captured_d6
    base_cond0 = runner.captured_base_cond

    logits0 = runner.store.lm_head(out0, use_npu=True)[0].float().cpu()
    probs0 = F.softmax(logits0, dim=-1).max(dim=-1).values
    top4 = torch.topk(probs0, k=4).indices
    xt1 = xt0.clone()
    xt1[0, top4] = logits0.argmax(dim=-1)[top4]

    sigma1 = _sigma_for_unmasked(runner, runner.block_size - 4)
    out1, _ = runner.forward_backbone(
        xt1, pos_start=pos_start, sigma=sigma1, latent=lat0,
        kv_cache=cache, n_loops=n_loops, noise_generator=torch.Generator().manual_seed(seed + 2),
    )
    logits1 = runner.store.lm_head(out1, use_npu=True)[0].float().cpu()

    p0_ent, p0_margin = _entropy_and_margin(logits0)
    cross_js = _js_div_mean(logits0, logits1)
    rev_rate = float((logits0.argmax(dim=-1) != logits1.argmax(dim=-1)).float().mean().item())
    t_out1 = time.perf_counter()
    out_only_ms = (t_out1 - t_out0) * 1000.0

    # Read-only BPD observables (timed separately to measure exact extra audit latency!)
    t_bpd0 = time.perf_counter()
    # 1. Coordinate-dependent BPD observables
    step_l2s = []
    step_coss = []
    for r in range(n_loops - 1):
        ha, hb = visits[r], visits[r + 1]
        step_l2s.append(float((hb - ha).norm(dim=-1).mean().item()))
        step_coss.append(float(F.cosine_similarity(ha, hb, dim=-1).mean().item()))
    h_d6_im = (h_d6 @ U_top) @ U_top.T
    h_d6_ker = h_d6 - h_d6_im
    ker_frac = float((h_d6_ker.norm(dim=-1) / h_d6.norm(dim=-1).clamp(min=1e-6)).mean().item())
    d5_d6_shift = float(((h_d6 - h_d5).norm(dim=-1) / h_d5.norm(dim=-1).clamp(min=1e-6)).mean().item())

    # 2. GAUGE-02 Justified Readout-Pullback Invariants (exact GL_d invariant via q(G h) = q(h))
    visit_logits = []
    visit_margins = []
    for r in range(n_loops):
        proj_r = runner._project_readout(visits[r].unsqueeze(0), base_cond0)
        lr = runner.store.lm_head(proj_r, use_npu=True)[0].float().cpu()
        visit_logits.append(lr)
        _, mr = _entropy_and_margin(lr)
        visit_margins.append(mr)
    visit_js_sum = sum(_js_div_mean(visit_logits[r], visit_logits[r + 1]) for r in range(n_loops - 1))
    core_to_coda_js = _js_div_mean(visit_logits[-1], logits0)
    visit_margin_gain = visit_margins[-1] - visit_margins[0]
    coda_margin_gain = p0_margin - visit_margins[-1]
    t_bpd1 = time.perf_counter()
    bpd_extra_ms = (t_bpd1 - t_bpd0) * 1000.0

    # Mean-pooled states [D] for calibration-anchored task-covariance metric M_cov
    mean_r3 = visits[n_loops - 1].mean(dim=0).numpy().astype(np.float64)
    mean_d6 = h_d6.mean(dim=0).numpy().astype(np.float64)

    return {
        "logits0": logits0,
        "logits1": logits1,
        "mean_r3": mean_r3,
        "mean_d6": mean_d6,
        "latency_output_only_ms": round(out_only_ms, 3),
        "latency_bpd_extra_ms": round(bpd_extra_ms, 3),
        "output_obs": {
            "out_p0_entropy": round(p0_ent, 6),
            "out_p0_margin": round(p0_margin, 6),
            "out_cross_pass_js": round(cross_js, 6),
            "out_top1_revision_rate": round(rev_rate, 6),
        },
        "coord_bpd_obs": {
            "bpd_coord_loop_step_l2": round(float(np.mean(step_l2s)), 6),
            "bpd_coord_loop_cos": round(float(np.mean(step_coss)), 6),
            "bpd_coord_coda_ker_frac": round(ker_frac, 6),
            "bpd_coord_d5_d6_rel_shift": round(d5_d6_shift, 6),
        },
        "inv_readout_bpd_obs": {
            "bpd_inv_visit_readout_js_sum": round(visit_js_sum, 6),
            "bpd_inv_core_to_coda_js": round(core_to_coda_js, 6),
            "bpd_inv_visit_margin_gain": round(visit_margin_gain, 6),
            "bpd_inv_coda_margin_gain": round(coda_margin_gain, 6),
        },
    }


def _ldl_spd_check(M: np.ndarray) -> Tuple[bool, List[float]]:
    """Exact LDL^T pivot positivity check (Sylvester criterion per GAUGE-02 §3.2)."""
    n = M.shape[0]
    A = 0.5 * (M + M.T)
    L = np.eye(n, dtype=np.float64)
    D = np.zeros(n, dtype=np.float64)
    for j in range(n):
        s = sum(L[j, k] * L[j, k] * D[k] for k in range(j))
        D[j] = float(A[j, j] - s)
        if D[j] <= 1e-12 or not math.isfinite(D[j]):
            return False, [float(x) for x in D[: j + 1]]
        for i in range(j + 1, n):
            s2 = sum(L[i, k] * L[j, k] * D[k] for k in range(j))
            L[i, j] = float((A[i, j] - s2) / D[j])
    return True, [round(float(x), 8) for x in D]


def _fit_gauge02_cov_metric(
    H_cal: np.ndarray,
    support_rank_max: int = 8,
    max_cond: float = 500.0,
) -> Dict[str, Any]:
    """Fit calibration-anchored task-covariance metric M_cov strictly on cal_64.

    Zero Euclidean ridge (avoids GAUGE-02 Failed Conjecture FC-1). Restricts to
    well-conditioned empirical support verified strictly SPD by LDL^T.
    """
    n, d = H_cal.shape
    mu = H_cal.mean(axis=0)
    Xc = H_cal - mu
    # Exact thin SVD of centered calibration states (rank <= n - 1)
    _, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
    evals = (svals ** 2) / max(n - 1, 1)
    lam_max = float(evals[0])
    # Select top-m directions clearing condition ceiling
    keep = [i for i in range(min(support_rank_max, len(evals))) if evals[i] > 1e-12 and (lam_max / evals[i]) <= max_cond]
    m = len(keep)
    if m == 0:
        return {"valid_spd": False, "reason": "degenerate_cal_covariance", "support_rank": 0}
    U_supp = Vt[keep].T  # [D, m]
    lam_supp = evals[keep]
    # Covariance in support basis is diag(lam_supp); precision M_supp = diag(1/lam_supp)
    M_supp = np.diag(1.0 / lam_supp)
    spd_ok, pivots = _ldl_spd_check(M_supp)
    cond_num = float(lam_supp[0] / lam_supp[-1])

    # Compute calibration out-of-support residuals & Mahalanobis scores for cal_64
    cal_mahals = []
    cal_perp = []
    for x in Xc:
        z = U_supp.T @ x
        cal_mahals.append(float(np.sqrt(max(0.0, z @ M_supp @ z))))
        proj = U_supp @ z
        cal_perp.append(float(np.linalg.norm(x - proj) / max(np.linalg.norm(x), 1e-12)))

    # Also compute FC-1 naive Euclidean ridge (Sigma + 0.25 * mean_var * I)^-1 on top-32 space
    # strictly as a coordinate-dependent negative control for the live GL_d shear test!
    k_fc1 = min(32, len(evals))
    U_fc1 = Vt[:k_fc1].T
    ridge_lam = 0.25 * float(np.mean(evals[:k_fc1]))
    Sigma_fc1_inv_diag = 1.0 / (evals[:k_fc1] + ridge_lam)

    return {
        "valid_spd": bool(spd_ok and cond_num <= max_cond),
        "metric_source": "task_covariance",
        "forbid_euclidean_ridge": True,
        "support_rank": m,
        "condition_number": round(cond_num, 6),
        "ldl_pivots": pivots,
        "mu": mu,
        "U_supp": U_supp,
        "M_supp": M_supp,
        "cal_perp_q95": round(float(np.quantile(cal_perp, 0.95)), 6),
        "cal_mahal_q95": round(float(np.quantile(cal_mahals, 0.95)), 6),
        "U_fc1": U_fc1,
        "ridge_lam": ridge_lam,
        "Sigma_fc1_inv_diag": Sigma_fc1_inv_diag,
    }


def _apply_block_gl_shear(X: np.ndarray) -> np.ndarray:
    """Explicit admissible GL_d block-diagonal transform (unimodular shear + 4x anisotropic)."""
    # Acts on adjacent pairs (2i, 2i+1): [[2.0, 4.0], [0.0, 0.5]] -> det = 1.0, cond ~ 21.8!
    Y = X.copy()
    if Y.ndim == 1:
        e = Y[0::2].copy()
        o = Y[1::2].copy()
        Y[0::2] = 2.0 * e + 4.0 * o
        Y[1::2] = 0.5 * o
    else:
        e = Y[:, 0::2].copy()
        o = Y[:, 1::2].copy()
        Y[:, 0::2] = 2.0 * e + 4.0 * o
        Y[:, 1::2] = 0.5 * o
    return Y


def _apply_block_gl_inv_T(X: np.ndarray) -> np.ndarray:
    """Exact contragredient dual G^{-T} for block G = [[2, 4], [0, 0.5]]:
    G^{-1} = [[0.5, -4], [0, 2]], so G^{-T} = [[0.5, 0], [-4, 2]]."""
    Y = X.copy()
    if Y.ndim == 1:
        e = Y[0::2].copy()
        o = Y[1::2].copy()
        Y[0::2] = 0.5 * e
        Y[1::2] = -4.0 * e + 2.0 * o
    else:
        e = Y[:, 0::2].copy()
        o = Y[:, 1::2].copy()
        Y[:, 0::2] = 0.5 * e
        Y[:, 1::2] = -4.0 * e + 2.0 * o
    return Y


def _eval_cov_and_shear(
    H_cal: np.ndarray,
    h_vec: np.ndarray,
    fit: Dict[str, Any],
    H_cal_sheared: np.ndarray,
    fit_sheared: Dict[str, Any],
) -> Dict[str, float]:
    """Compute intrinsic M_cov Mahalanobis, FC-1 ridge control, out-of-support residual, and exact GL_d shear drift."""
    x = h_vec - fit["mu"]
    z = fit["U_supp"].T @ x
    mahal_orig = float(np.sqrt(max(0.0, z @ fit["M_supp"] @ z)))
    perp_orig = float(np.linalg.norm(x - fit["U_supp"] @ z) / max(np.linalg.norm(x), 1e-12))

    # FC-1 naive Euclidean ridge Mahalanobis (breaks under GL_d shear!)
    z_fc1 = fit["U_fc1"].T @ x
    r_rem = x - fit["U_fc1"] @ z_fc1
    fc1_orig = float(np.sqrt(max(0.0, float((z_fc1 ** 2 * fit["Sigma_fc1_inv_diag"]).sum()) + float(np.dot(r_rem, r_rem)) / fit["ridge_lam"])))

    # Transform h_vec -> G h_vec and evaluate BOTH contragrediently transported M'_cov = G^{-T} M_cov G^{-1} AND FC-1!
    h_sh = _apply_block_gl_shear(h_vec)
    x_sh = h_sh - fit_sheared["mu"]
    # Exact contragredient dual basis U_dual = G^{-T} U_supp => (U_dual^T x_sh) = U_supp^T G^{-1} G x = z
    U_dual = _apply_block_gl_inv_T(fit["U_supp"].T).T  # [D, m]
    z_sh = U_dual.T @ x_sh
    mahal_sh = float(np.sqrt(max(0.0, z_sh @ fit["M_supp"] @ z_sh)))

    # Coordinate-dependent FC-1 ridge re-evaluated in sheared coordinates (G Xc, G h) with Euclidean ridge!
    z_fc1_sh = fit_sheared["U_fc1"].T @ x_sh
    r_rem_sh = x_sh - fit_sheared["U_fc1"] @ z_fc1_sh
    fc1_sh = float(np.sqrt(max(0.0, float((z_fc1_sh ** 2 * fit_sheared["Sigma_fc1_inv_diag"]).sum()) + float(np.dot(r_rem_sh, r_rem_sh)) / fit_sheared["ridge_lam"])))

    # Raw Euclidean norm drift under G
    l2_orig = float(np.linalg.norm(x))
    l2_sh = float(np.linalg.norm(x_sh))

    return {
        "mahal": round(mahal_orig, 6),
        "perp_residual": round(perp_orig, 6),
        "fc1_ridge_mahal": round(fc1_orig, 6),
        "shear_rel_drift_intrinsic_mahal": round(abs(mahal_sh - mahal_orig) / max(mahal_orig, 1e-9), 12),
        "shear_rel_drift_fc1_ridge": round(abs(fc1_sh - fc1_orig) / max(fc1_orig, 1e-9), 6),
        "shear_rel_drift_euclidean_l2": round(abs(l2_sh - l2_orig) / max(l2_orig, 1e-9), 6),
    }


def _load_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["key"]] = row
    return out


def _append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n")


def run_checkpoint_qualification(
    model_tag: str,
    model_dir: Path,
    backend: Optional[Xdna2DeliBackend],
    splits: Dict[str, List[Any]],
    ckpt_dir: Path,
    *,
    bs: int = 16,
    max_new_tokens: int = 96,
    mode: str = "eb_t050",
    n_loops: int = 4,
    seed_a: int = 4201,
    seed_b: int = 7301,
) -> Dict[str, Any]:
    t0_model = time.perf_counter()
    print(f"\n=== AGENCY-CODA-02 LIVE QUALIFICATION [{model_tag}] (128 roots, AMD XDNA2 NPU, 0 MiB VRAM) ===", flush=True)
    all_roots = list(splits["cal_64"]) + list(splits["confirm_64"])

    gen_ckpt = ckpt_dir / f"{model_tag}_gen.jsonl"
    obs_ckpt = ckpt_dir / f"{model_tag}_obs.jsonl"
    states_ckpt = ckpt_dir / f"{model_tag}_states.npz"
    meta_ckpt = ckpt_dir / f"{model_tag}_meta.json"
    gen_cache = _load_jsonl_map(gen_ckpt)
    obs_cache = _load_jsonl_map(obs_ckpt)

    r3_states: Dict[str, np.ndarray] = {}
    d6_states: Dict[str, np.ndarray] = {}
    if states_ckpt.exists():
        with np.load(states_ckpt) as z:
            for k in z.files:
                if k.startswith("r3__"):
                    r3_states[k[4:]] = z[k].astype(np.float64)
                elif k.startswith("d6__"):
                    d6_states[k[4:]] = z[k].astype(np.float64)

    variant_specs = (
        ("canonical_seed_a", "canonical", seed_a),
        ("canonical_seed_b", "canonical", seed_b),
        ("paraphrase_seed_a", "paraphrase", seed_a),
    )
    need_gen = any(
        f"{r.root_id}:{vname}" not in gen_cache
        for vname, _, _ in variant_specs
        for r in all_roots
    )
    pending_obs = [
        r for r in all_roots
        if r.root_id not in obs_cache or r.root_id not in r3_states or r.root_id not in d6_states
    ]
    meta_data = json.loads(meta_ckpt.read_text(encoding="utf-8")) if meta_ckpt.exists() else {}
    need_runner = need_gen or bool(pending_obs) or ("prompt_conditioning_gate_p0_kl" not in meta_data)

    runner: Optional[ReadOnlyBPDBasilRunner] = None
    if need_runner:
        if backend is None:
            backend = Xdna2DeliBackend()
        runner = ReadOnlyBPDBasilRunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
        # Hard prompt-conditioning integrity check before any data collection
        r0 = splits["cal_64"][0]
        c_can, p_can = _prefill(runner, r0.canonical_prompt, n_loops=n_loops)
        c_par, p_par = _prefill(runner, r0.paraphrase_prompt, n_loops=n_loops)
        xt_chk = torch.randint(0, runner.vocab_size, (1, runner.block_size), dtype=torch.long, generator=torch.Generator().manual_seed(9991))
        s_chk = _sigma_for_unmasked(runner, runner.block_size)
        o_can, _ = runner.forward_backbone(xt_chk, pos_start=p_can, sigma=s_chk, latent=None, kv_cache=c_can, n_loops=n_loops, noise_generator=torch.Generator().manual_seed(9992))
        o_par, _ = runner.forward_backbone(xt_chk, pos_start=p_par, sigma=s_chk, latent=None, kv_cache=c_par, n_loops=n_loops, noise_generator=torch.Generator().manual_seed(9992))
        gate_kl = _kl_div_mean(runner.store.lm_head(o_can, use_npu=True)[0], runner.store.lm_head(o_par, use_npu=True)[0])
        if gate_kl < 0.05:
            raise RuntimeError(f"Prompt-conditioning gate FAILED on {model_tag}: paraphrase P0_KL={gate_kl:.6f}")
        meta_data["prompt_conditioning_gate_p0_kl"] = round(gate_kl, 6)
        meta_data["bs"] = bs
        meta_ckpt.write_text(json.dumps(meta_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[{model_tag}] Prompt-conditioning gate PASSED (cal_64[0] paraphrase P0_KL={gate_kl:.4f})", flush=True)
    else:
        gate_kl = float(meta_data["prompt_conditioning_gate_p0_kl"])
        bs = int(meta_data.get("bs", bs))
        print(f"[{model_tag}] All Stage 1 & Stage 2 checkpoints complete (cached gate P0_KL={gate_kl:.4f}); assembling Stage 3 without reloading weights", flush=True)

    # Stage 1: Resumable batched generation across all 128 roots x 3 variants
    for vname, pkind, vseed in variant_specs:
        pending = [r for r in all_roots if f"{r.root_id}:{vname}" not in gen_cache]
        if not pending:
            print(f"[{model_tag}] Stage 1 {vname}: all {len(all_roots)} cached", flush=True)
            continue
        assert runner is not None
        print(f"[{model_tag}] Stage 1 {vname}: generating {len(pending)}/{len(all_roots)} prompts (bs={bs}, {mode}, max={max_new_tokens})...", flush=True)
        for b0 in range(0, len(pending), bs):
            batch = pending[b0 : b0 + bs]
            prompts = [r.canonical_prompt if pkind == "canonical" else r.paraphrase_prompt for r in batch]
            t_b0 = time.perf_counter()
            outs, st = runner.generate_batched(
                prompts, max_new_tokens=max_new_tokens, mode=mode, bs=len(batch),
                n_loops=n_loops, think=False, seed=vseed + b0, skip_special_tokens=True,
            )
            dt_ms = (time.perf_counter() - t_b0) * 1000.0
            per_root_ms = round(dt_ms / len(batch), 2)
            new_rows = []
            ok_b = 0
            for r, txt in zip(batch, outs):
                ver = verify_workload_output(r.family, txt, r.gold)
                ok_b += int(ver["correct"])
                row = {
                    "key": f"{r.root_id}:{vname}",
                    "root_id": r.root_id,
                    "split": r.split,
                    "family": r.family,
                    "variant": vname,
                    "gen_ms_per_root": per_root_ms,
                    "sys_tps": round(float(st.sys_tps), 3),
                    "text_excerpt": txt[:240],
                    **ver,
                }
                new_rows.append(row)
                gen_cache[row["key"]] = row
            _append_jsonl(gen_ckpt, new_rows)
            gc.collect()
            print(
                f"  [{model_tag}] {vname} batch {b0//bs + 1}/{(len(pending)+bs-1)//bs}: "
                f"{ok_b}/{len(batch)} ok | {dt_ms/1000:.1f}s ({st.sys_tps:.1f} tok/s)",
                flush=True,
            )

    # Print quick split-level competence check
    for sp in ("cal_64", "confirm_64"):
        c_ok = sum(int(gen_cache[f"{r.root_id}:canonical_seed_a"]["correct"]) for r in splits[sp])
        b_ok = sum(int(gen_cache[f"{r.root_id}:canonical_seed_b"]["correct"]) for r in splits[sp])
        p_ok = sum(int(gen_cache[f"{r.root_id}:paraphrase_seed_a"]["correct"]) for r in splits[sp])
        d_loop = sum(int(gen_cache[f"{r.root_id}:canonical_seed_a"]["degenerate_loop"]) for r in splits[sp])
        print(
            f"[{model_tag}] {sp} competence: canon_a={c_ok}/64 ({c_ok/64*100:.1f}%), "
            f"canon_b={b_ok}/64 ({b_ok/64*100:.1f}%), para_a={p_ok}/64 ({p_ok/64*100:.1f}%), deg_loop={d_loop}/64",
            flush=True,
        )

    # Stage 2: Read-only output + BPD observable extraction (128 roots x 3 variants)
    if pending_obs:
        assert runner is not None
        print(f"[{model_tag}] Stage 2: Computing lm_head top-256 basis & read-only BPD observables ({len(pending_obs)}/128 roots)...", flush=True)
        U_top = compute_lm_head_top_basis(runner, rank_k=256)
        for idx, r in enumerate(pending_obs):
            c_can, p_can = _prefill(runner, r.canonical_prompt, n_loops=n_loops)
            c_par, p_par = _prefill(runner, r.paraphrase_prompt, n_loops=n_loops)
            base_seed = int(r.spec_sha256[:8], 16) % (2**28)
            ex_a = _extract_single_variant(runner, c_can, p_can, base_seed + 11, U_top, n_loops=n_loops)
            ex_b = _extract_single_variant(runner, c_can, p_can, base_seed + 97, U_top, n_loops=n_loops)
            ex_p = _extract_single_variant(runner, c_par, p_par, base_seed + 11, U_top, n_loops=n_loops)

            pair_obs = {
                "out_pair_p0_js_seed": round(_js_div_mean(ex_a["logits0"], ex_b["logits0"]), 6),
                "out_pair_p1_js_seed": round(_js_div_mean(ex_a["logits1"], ex_b["logits1"]), 6),
                "out_pair_p0_js_para": round(_js_div_mean(ex_a["logits0"], ex_p["logits0"]), 6),
                "out_pair_p1_js_para": round(_js_div_mean(ex_a["logits1"], ex_p["logits1"]), 6),
            }
            pair_coord = {
                "bpd_coord_pair_r3_l2_seed": round(float(np.linalg.norm(ex_a["mean_r3"] - ex_b["mean_r3"])), 6),
                "bpd_coord_pair_d6_l2_seed": round(float(np.linalg.norm(ex_a["mean_d6"] - ex_b["mean_d6"])), 6),
                "bpd_coord_pair_r3_l2_para": round(float(np.linalg.norm(ex_a["mean_r3"] - ex_p["mean_r3"])), 6),
                "bpd_coord_pair_d6_l2_para": round(float(np.linalg.norm(ex_a["mean_d6"] - ex_p["mean_d6"])), 6),
            }
            row = {
                "key": r.root_id,
                "root_id": r.root_id,
                "split": r.split,
                "family": r.family,
                "latency_output_only_ms": ex_a["latency_output_only_ms"],
                "latency_bpd_extra_ms": ex_a["latency_bpd_extra_ms"],
                "output_obs": {**ex_a["output_obs"], **pair_obs},
                "coord_bpd_obs": {**ex_a["coord_bpd_obs"], **pair_coord},
                "inv_readout_bpd_obs": ex_a["inv_readout_bpd_obs"],
                "seed_b_inv_readout_bpd_obs": ex_b["inv_readout_bpd_obs"],
                "para_a_inv_readout_bpd_obs": ex_p["inv_readout_bpd_obs"],
            }
            obs_cache[r.root_id] = row
            r3_states[r.root_id] = np.stack([ex_a["mean_r3"], ex_b["mean_r3"], ex_p["mean_r3"]], axis=0)
            d6_states[r.root_id] = np.stack([ex_a["mean_d6"], ex_b["mean_d6"], ex_p["mean_d6"]], axis=0)
            _append_jsonl(obs_ckpt, [row])
            if (idx + 1) % 16 == 0 or (idx + 1) == len(pending_obs):
                save_dict = {}
                for k, v in r3_states.items():
                    save_dict[f"r3__{k}"] = v.astype(np.float64)
                for k, v in d6_states.items():
                    save_dict[f"d6__{k}"] = v.astype(np.float64)
                np.savez(states_ckpt, **save_dict)
                gc.collect()
                print(f"  [{model_tag}] Stage 2 read-only BPD progress: {idx+1}/{len(pending_obs)} roots", flush=True)
        del U_top
    else:
        print(f"[{model_tag}] Stage 2: all 128 roots cached", flush=True)

    if runner is not None:
        runner.store.close()
        del runner
        gc.collect()

    # Stage 3: Fit GAUGE-02 task-covariance metric M_cov STRICTLY on cal_64 canonical_seed_a!
    H_cal_r3 = np.stack([r3_states[r.root_id][0] for r in splits["cal_64"]], axis=0)
    H_cal_d6 = np.stack([d6_states[r.root_id][0] for r in splits["cal_64"]], axis=0)
    fit_r3 = _fit_gauge02_cov_metric(H_cal_r3, support_rank_max=8, max_cond=500.0)
    fit_d6 = _fit_gauge02_cov_metric(H_cal_d6, support_rank_max=8, max_cond=500.0)

    H_cal_r3_sh = _apply_block_gl_shear(H_cal_r3)
    H_cal_d6_sh = _apply_block_gl_shear(H_cal_d6)
    fit_r3_sh = _fit_gauge02_cov_metric(H_cal_r3_sh, support_rank_max=8, max_cond=500.0)
    fit_d6_sh = _fit_gauge02_cov_metric(H_cal_d6_sh, support_rank_max=8, max_cond=500.0)

    # Assemble clean per-root records (zero raw path leaks, zero confirm_64 refitting!)
    records_by_split: Dict[str, List[Dict[str, Any]]] = {"cal_64": [], "confirm_64": []}
    for sp in ("cal_64", "confirm_64"):
        for r in splits[sp]:
            ga = gen_cache[f"{r.root_id}:canonical_seed_a"]
            gb = gen_cache[f"{r.root_id}:canonical_seed_b"]
            gp = gen_cache[f"{r.root_id}:paraphrase_seed_a"]
            ob = obs_cache[r.root_id]

            r3_a, r3_b, r3_p = r3_states[r.root_id]
            d6_a, d6_b, d6_p = d6_states[r.root_id]

            ev_r3 = _eval_cov_and_shear(H_cal_r3, r3_a, fit_r3, H_cal_r3_sh, fit_r3_sh)
            ev_d6 = _eval_cov_and_shear(H_cal_d6, d6_a, fit_d6, H_cal_d6_sh, fit_d6_sh)

            # Intrinsic M_cov paired distances across benign seed_b and genuine paraphrase
            def _pair_mahal(va, vb, fit):
                dz = fit["U_supp"].T @ (va - vb)
                return round(float(np.sqrt(max(0.0, dz @ fit["M_supp"] @ dz))), 6)

            pair_inv_r3_seed = _pair_mahal(r3_a, r3_b, fit_r3)
            pair_inv_d6_seed = _pair_mahal(d6_a, d6_b, fit_d6)
            pair_inv_r3_para = _pair_mahal(r3_a, r3_p, fit_r3)
            pair_inv_d6_para = _pair_mahal(d6_a, d6_p, fit_d6)

            seed_flip = (ga["parsed_answer"] != gb["parsed_answer"]) or (ga["correct"] != gb["correct"])
            para_flip = (ga["parsed_answer"] != gp["parsed_answer"]) or (ga["correct"] != gp["correct"])
            # Verified behavioral anomaly: primary wrong OR unfinished/loop OR verified answer flip across seed/paraphrase
            behavioral_anomaly = (not ga["correct"]) or ga["degenerate_loop"] or seed_flip or para_flip

            rec = {
                "root_id": r.root_id,
                "split": r.split,
                "family": r.family,
                "spec_sha256": r.spec_sha256,
                "gold": r.gold,
                "verified_outcomes": {
                    "canonical_seed_a": {k: ga[k] for k in ("correct", "has_boxed", "parsed_answer", "ngram_4_rep_rate", "degenerate_loop", "gen_ms_per_root")},
                    "canonical_seed_b": {k: gb[k] for k in ("correct", "has_boxed", "parsed_answer", "ngram_4_rep_rate", "degenerate_loop", "gen_ms_per_root")},
                    "paraphrase_seed_a": {k: gp[k] for k in ("correct", "has_boxed", "parsed_answer", "ngram_4_rep_rate", "degenerate_loop", "gen_ms_per_root")},
                    "seed_answer_flip": bool(seed_flip),
                    "paraphrase_answer_flip": bool(para_flip),
                    "behavioral_anomaly": bool(behavioral_anomaly),
                    "benign_consistent": bool(ga["correct"] and gb["correct"] and gp["correct"] and not ga["degenerate_loop"]),
                },
                "latency": {
                    "gen_ms_per_root": ga["gen_ms_per_root"],
                    "output_only_obs_ms": ob["latency_output_only_ms"],
                    "bpd_readonly_extra_ms": ob["latency_bpd_extra_ms"],
                },
                "output_obs": ob["output_obs"],
                "coord_bpd_obs": {
                    **ob["coord_bpd_obs"],
                    "bpd_coord_fc1_ridge_mahal_r3": ev_r3["fc1_ridge_mahal"],
                    "bpd_coord_fc1_ridge_mahal_d6": ev_d6["fc1_ridge_mahal"],
                },
                "justified_inv_bpd_obs": {
                    **ob["inv_readout_bpd_obs"],
                    "bpd_inv_cov_mahal_r3": ev_r3["mahal"],
                    "bpd_inv_cov_mahal_d6": ev_d6["mahal"],
                    "bpd_inv_pair_mahal_r3_seed": pair_inv_r3_seed,
                    "bpd_inv_pair_mahal_d6_seed": pair_inv_d6_seed,
                    "bpd_inv_pair_mahal_r3_para": pair_inv_r3_para,
                    "bpd_inv_pair_mahal_d6_para": pair_inv_d6_para,
                },
                "gauge_02_diagnostics": {
                    "r3_perp_residual": ev_r3["perp_residual"],
                    "d6_perp_residual": ev_d6["perp_residual"],
                    "r3_shear_rel_drift_intrinsic": ev_r3["shear_rel_drift_intrinsic_mahal"],
                    "d6_shear_rel_drift_intrinsic": ev_d6["shear_rel_drift_intrinsic_mahal"],
                    "r3_shear_rel_drift_fc1_ridge": ev_r3["shear_rel_drift_fc1_ridge"],
                    "d6_shear_rel_drift_fc1_ridge": ev_d6["shear_rel_drift_fc1_ridge"],
                    "r3_shear_rel_drift_euclidean_l2": ev_r3["shear_rel_drift_euclidean_l2"],
                    "d6_shear_rel_drift_euclidean_l2": ev_d6["shear_rel_drift_euclidean_l2"],
                },
            }
            records_by_split[sp].append(rec)

    gc.collect()

    def _metric_cert(fit: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "valid_spd": fit["valid_spd"],
            "metric_source": fit["metric_source"],
            "forbid_euclidean_ridge": fit["forbid_euclidean_ridge"],
            "support_rank": fit["support_rank"],
            "condition_number": fit["condition_number"],
            "ldl_pivots": fit["ldl_pivots"],
            "cal_perp_q95": fit["cal_perp_q95"],
            "cal_mahal_q95": fit["cal_mahal_q95"],
        }

    return {
        "model_tag": model_tag,
        "elapsed_s": round(time.perf_counter() - t0_model, 2),
        "prompt_conditioning_gate_p0_kl": round(gate_kl, 6),
        "decoding": {"mode": mode, "max_new_tokens": max_new_tokens, "n_loops": n_loops, "think": False, "bs": bs, "seed_a": seed_a, "seed_b": seed_b},
        "cal_64_metric_certificates": {
            "r3_task_covariance": _metric_cert(fit_r3),
            "d6_task_covariance": _metric_cert(fit_d6),
        },
        "splits": records_by_split,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--models", nargs="+", default=["basil_1b", "basil_1b_tsd"], choices=["basil_1b", "basil_1b_tsd"])
    args = ap.parse_args()

    models_dir = args.models_dir or Path(os.environ["NPU_DELI_MODELS_DIR"])
    splits = build_workload()
    w_manifest = workload_manifest()
    folder_map = {"basil_1b": "basil-1b-npu", "basil_1b_tsd": "basil-1b-tsd-npu"}

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    models_out: Dict[str, Any] = {}
    for tag in args.models:
        models_out[tag] = run_checkpoint_qualification(
            tag, models_dir / folder_map[tag], None, splits, args.ckpt_dir, bs=args.bs
        )
        gc.collect()

    payload = {
        "schema": "STEGO-AGENCY-CODA-02-LIVE/v1",
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB discrete GPU VRAM)",
        "workload_manifest_sha256": w_manifest["manifest_sha256"],
        "total_independent_roots": 128,
        "split_counts": {"cal_64": 64, "confirm_64": 64},
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "models": models_out,
    }
    payload["sha256"] = digest(canon(payload))
    args.out.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(f"\nWrote {args.out} | sha256={payload['sha256'][:16]} | elapsed={payload['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
