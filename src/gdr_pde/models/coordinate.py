import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Literal, Optional


def extract_patches_with_coords_v2(
    x: torch.Tensor,
    patch_size: int,
    *,
    pad: bool = False,
    pad_value: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """
    把 x(B,C,D,H,W) 切成 N 个 patch，每个 patch 的内容张量形状为 (B,C,D,P,P)，并返回
      - patches:   (B, N, C, D, P, P)
      - pid_grid:  (Hc, Wc)
      - ij:        (N, 2)
      - top_left:  (N, 2)
      - meta:      (6,) = (H, W, H_pad, W_pad, Hc, Wc)
    """
    assert x.ndim == 5, f"Expected x shape (B,C,D,H,W), got {tuple(x.shape)}"
    B, C, D, H, W = x.shape
    P = patch_size

    H_pad = (P - H % P) % P
    W_pad = (P - W % P) % P
    if H_pad != 0 or W_pad != 0:
        if not pad:
            raise ValueError(
                f"H,W must be divisible by patch_size={P}. Got H={H}, W={W}. "
                f"Set pad=True to auto-pad (H_pad={H_pad}, W_pad={W_pad})."
            )
        x = F.pad(x, (0, W_pad, 0, H_pad, 0, 0, 0, 0, 0, 0), mode="constant", value=pad_value)
        H2, W2 = H + H_pad, W + W_pad
    else:
        H2, W2 = H, W

    Hc, Wc = H2 // P, W2 // P
    N = Hc * Wc

    patches = x.unfold(dimension=-2, size=P, step=P)
    patches = patches.unfold(dimension=-2, size=P, step=P)
    patches = patches.permute(0, 3, 4, 1, 2, 5, 6).contiguous().view(B, N, C, D, P, P)

    pid_grid = torch.arange(N, device=x.device, dtype=torch.long).view(Hc, Wc)
    i = torch.arange(Hc, device=x.device, dtype=torch.long)
    j = torch.arange(Wc, device=x.device, dtype=torch.long)
    ii, jj = torch.meshgrid(i, j, indexing="ij")
    ij = torch.stack([ii.reshape(-1), jj.reshape(-1)], dim=-1)
    top_left = ij * P
    meta = torch.tensor([H, W, H_pad, W_pad, Hc, Wc], device=x.device, dtype=torch.long)

    return {
        "patches": patches,
        "pid_grid": pid_grid,
        "ij": ij,
        "top_left": top_left,
        "meta": meta,
    }


def iterate_patches_one_by_one(out: dict):
    patches = out["patches"]
    ij = out["ij"]
    top_left = out["top_left"]
    pid_grid = out["pid_grid"]
    meta = out["meta"]

    B, N, C, D, P, _ = patches.shape
    Hc, Wc = meta[4].item(), meta[5].item()
    print(f"B={B}, N={N}, (Hc,Wc)=({Hc},{Wc}), patch_size={P}")

    for pid in range(N):
        patch = patches[:, pid]
        i, j = ij[pid].tolist()
        h0, w0 = top_left[pid].tolist()
        _score = patch.abs().mean(dim=(1, 2, 3, 4))

    for i in range(Hc):
        for j in range(Wc):
            pid = pid_grid[i, j].item()
            patch = patches[:, pid]
            h0, w0 = (i * P, j * P)
            _ = patch, h0, w0


def iterate_patches_flattened(out: dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    patches = out["patches"]
    ij = out["ij"]
    top_left = out["top_left"]

    B, N, C, D, P, _ = patches.shape
    patches_bn = patches.reshape(B * N, C, D, P, P)
    ij_bn = ij.unsqueeze(0).repeat(B, 1, 1).reshape(B * N, 2)
    top_left_bn = top_left.unsqueeze(0).repeat(B, 1, 1).reshape(B * N, 2)
    return patches_bn, ij_bn, top_left_bn, B, N


def pool_fine_scores_to_latent(
    scores: torch.Tensor, latent_shape: tuple[int, int]
) -> torch.Tensor:
    height, width = scores.shape[-2:]
    latent_h, latent_w = map(int, latent_shape)
    if height % latent_h or width % latent_w:
        raise ValueError("fine score map is not exactly divisible by latent shape")
    block_h, block_w = height // latent_h, width // latent_w
    return scores.reshape(
        *scores.shape[:-2], latent_h, block_h, latent_w, block_w
    ).mean(dim=(-3, -1))


def top_fraction_mask(scores: torch.Tensor, ratio: float) -> torch.Tensor:
    if scores.ndim != 2 or not 0.0 < float(ratio) < 1.0:
        raise ValueError("scores must be [B,N] and ratio must be in (0,1)")
    count = max(1, round(scores.shape[1] * float(ratio)))
    order = torch.topk(scores, k=count, dim=1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(1, order, True)
    return mask


def compute_patch_energy_gradient_rank(
    out: Dict[str, torch.Tensor],
    *,
    dx: float = 1.0,
    dy: float = 1.0,
    method: Literal["central", "forward"] = "central",
    score_mode: str = "sum",
    ranking_mode: Literal["per_sample", "global"] = "per_sample",
    eps: float = 1e-12,
    # ---- compatibility kwargs ----
    periodic: Optional[bool] = None,
    reduce_cd: Optional[str] = None,
    rank_scope: Optional[str] = None,
    return_record: Optional[bool] = None,
) -> Dict[str, torch.Tensor]:
    """
    对 out["patches"] 中的每个 patch 计算能量/梯度指标，并返回分数与排名。

    兼容说明：
    - periodic: 当前 patch 内部局部差分实现不跨 patch 边界，因此该参数接收但不使用。
    - reduce_cd: 当前实现固定在 C,D,patch spatial 维上做求和聚合，因此该参数接收但不使用。
    - rank_scope: 兼容旧调用，若提供则覆盖 ranking_mode。
    - return_record: 当前实现始终返回 record，因此该参数接收但不影响返回结构。
    - score_mode 支持: "grad", "lap", "sum", "grad+lap"（其中 grad+lap 等价于 sum）。
    """
    del periodic, reduce_cd, return_record

    if rank_scope is not None:
        ranking_mode = rank_scope

    if score_mode == "grad+lap":
        score_mode = "sum"

    if ranking_mode not in {"per_sample", "global"}:
        raise ValueError(f"Unknown ranking_mode/rank_scope: {ranking_mode}")
    if score_mode not in {"grad", "lap", "sum"}:
        raise ValueError(f"Unknown score_mode: {score_mode}")

    patches_bn, ij_bn, top_left_bn, B, N = iterate_patches_flattened(out)
    BN, C, D, P, _ = patches_bn.shape

    if method == "central":
        if P < 3:
            raise ValueError(f"central difference requires P>=3, got P={P}")
        dxd = (patches_bn[..., 2:] - patches_bn[..., :-2]) / (2.0 * dx)
        dyd = (patches_bn[..., 2:, :] - patches_bn[..., :-2, :]) / (2.0 * dy)
        dxd_i = dxd[..., 1:-1, :]
        dyd_i = dyd[..., :, 1:-1]
        center = patches_bn[..., 1:-1, 1:-1]
        lap = (
            (patches_bn[..., 1:-1, 2:] - 2.0 * center + patches_bn[..., 1:-1, :-2]) / (dx * dx)
            + (patches_bn[..., 2:, 1:-1] - 2.0 * center + patches_bn[..., :-2, 1:-1]) / (dy * dy)
        )
        grad_energy_bn = (dxd_i.pow(2) + dyd_i.pow(2)).sum(dim=(1, 2, 3, 4))
        lap_energy_bn = lap.pow(2).sum(dim=(1, 2, 3, 4))
    elif method == "forward":
        if P < 2:
            raise ValueError(f"forward difference requires P>=2, got P={P}")
        dxd = (patches_bn[..., 1:] - patches_bn[..., :-1]) / dx
        dyd = (patches_bn[..., 1:, :] - patches_bn[..., :-1, :]) / dy
        dxd_i = dxd[..., :-1, :]
        dyd_i = dyd[..., :, :-1]
        if P < 3:
            lap_energy_bn = torch.zeros((BN,), device=patches_bn.device, dtype=patches_bn.dtype)
        else:
            center = patches_bn[..., 1:-1, 1:-1]
            lap = (
                (patches_bn[..., 1:-1, 2:] - 2.0 * center + patches_bn[..., 1:-1, :-2]) / (dx * dx)
                + (patches_bn[..., 2:, 1:-1] - 2.0 * center + patches_bn[..., :-2, 1:-1]) / (dy * dy)
            )
            lap_energy_bn = lap.pow(2).sum(dim=(1, 2, 3, 4))
        grad_energy_bn = (dxd_i.pow(2) + dyd_i.pow(2)).sum(dim=(1, 2, 3, 4))
    else:
        raise ValueError(f"Unknown method: {method}")

    if score_mode == "grad":
        score_bn = grad_energy_bn + eps
    elif score_mode == "lap":
        score_bn = lap_energy_bn + eps
    else:  # sum
        score_bn = grad_energy_bn + lap_energy_bn + eps

    grad_energy = grad_energy_bn.view(B, N)
    lap_energy = lap_energy_bn.view(B, N)
    score = score_bn.view(B, N)

    if ranking_mode == "per_sample":
        rank_idx = torch.argsort(score, dim=1, descending=True)
        rank = torch.empty_like(rank_idx)
        rank.scatter_(1, rank_idx, torch.arange(N, device=score.device).view(1, N).expand(B, N))
    else:
        flat = score.reshape(-1)
        order = torch.argsort(flat, descending=True)
        rank_flat = torch.empty_like(order)
        rank_flat[order] = torch.arange(B * N, device=score.device)
        rank = rank_flat.view(B, N)
        rank_idx = torch.argsort(score, dim=1, descending=True)

    ij = ij_bn.view(B, N, 2)
    top_left = top_left_bn.view(B, N, 2)
    pid = torch.arange(N, device=score.device, dtype=torch.long).view(1, N, 1).expand(B, N, 1)
    record = torch.cat([pid, ij, top_left], dim=-1)

    return {
        "grad_energy": grad_energy,
        "lap_energy": lap_energy,
        "score": score,
        "rank": rank,
        "rank_idx": rank_idx,
        "ij": ij,
        "top_left": top_left,
        "record": record,
    }


def compute_runtime_gradient_condition(
    x: torch.Tensor,
    patch_size: int,
    latent_shape: tuple[int, int],
    ratio: float,
    score_mode: str,
    dx: float = 1.0,
    dy: float = 1.0,
    return_fine: bool = False,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """Return runtime routing scores plus pooled raw first-derivative energy.

    ``scores`` and ``high_mask`` retain the production routing computation.
    ``gradient_scores`` pools ``grad_energy`` without adding the scorer epsilon.
    ``return_fine`` exposes the existing fine diagnostics to the route module.
    """
    patches = extract_patches_with_coords_v2(
        x, patch_size=int(patch_size), pad=False
    )
    fine_shape = tuple(int(value) for value in patches["meta"][4:6])
    fine_result = compute_patch_energy_gradient_rank(
        patches,
        dx=dx,
        dy=dy,
        method="central",
        score_mode=score_mode,
        ranking_mode="per_sample",
    )
    fine_scores = fine_result["score"].view(x.shape[0], *fine_shape)
    scores = pool_fine_scores_to_latent(fine_scores, latent_shape).flatten(1)
    fine_gradient_scores = fine_result["grad_energy"].view(
        x.shape[0], *fine_shape
    )
    gradient_scores = pool_fine_scores_to_latent(
        fine_gradient_scores, latent_shape
    ).flatten(1)
    result: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
        "scores": scores,
        "high_mask": top_fraction_mask(scores, ratio),
        "gradient_scores": gradient_scores,
    }
    if return_fine:
        result["fine"] = {
            "score": fine_result["score"],
            "rank": fine_result["rank"],
            "record": fine_result["record"],
            "pid_grid": patches["pid_grid"],
            "ij": patches["ij"],
            "top_left": patches["top_left"],
            "meta": patches["meta"],
        }
    return result


if __name__ == "__main__":
    B, C, D, H, W = 4, 2, 8, 64, 64
    P = 4
    x = torch.randn(B, C, D, H, W)
    out = extract_patches_with_coords_v2(x, patch_size=P, pad=False)
    res = compute_patch_energy_gradient_rank(
        out,
        dx=1.0,
        dy=1.0,
        method="central",
        periodic=False,
        reduce_cd="sum",
        score_mode="grad+lap",
        rank_scope="per_sample",
        return_record=True,
    )
    print("score shape:", res["score"].shape)
    print("rank shape:", res["rank"].shape)
    print("record shape:", res["record"].shape)
