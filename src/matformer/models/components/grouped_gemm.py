"""Variable-group grouped GEMM (MoE expert dispatch) in Triton.

Computes, for tokens already sorted into contiguous per-expert groups, the
expert MLP  y = relu(x @ W1^T + b1) @ W2^T + b2  where each group e uses its own
weight slice.  This is the "grouped GEMM" that makes *sparse* MoE (variable
tokens per expert) run in a couple of kernel launches instead of an E-way
Python loop — the dense (equal-group) case is already handled by torch.bmm.

Two kernels cover forward and backward:
  _gmm_ab   : token-grouped   C[T, Nb]      , C_e = A_e   @ B_e   (fwd y, dgrad dx)
  _gmm_atb  : group-reducing  C[E, Ka, Nb]  , C_e = A_e^T @ B_e   (wgrad dW)

Everything is fp16/bf16-friendly (tl.dot accumulates in fp32).  Falls back to a
per-group cuBLAS loop in MoEBlock when Triton/CUDA is unavailable.
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


if _HAVE_TRITON:

    # BLOCK_M is fixed (not autotuned) for _gmm_ab because the host precomputes the
    # row-tile → group map against it; autotune only the N/K tiling + warps/stages.
    _BM = 64

    _AB_CONFIGS = [
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 32}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 32}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 64}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_N': 256, 'BLOCK_K': 64}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 64}, num_warps=4, num_stages=4),
    ]
    _ATB_CONFIGS = [
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 64,  'BLOCK_K': 32}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64,  'BLOCK_K': 32}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 128, 'BLOCK_K': 64}, num_warps=8, num_stages=3),
    ]

    @triton.autotune(configs=_AB_CONFIGS, key=['Ka', 'Nb'])
    @triton.jit
    def _gmm_ab_kernel(
        a_ptr, b_ptr, c_ptr,
        mt_group_ptr, mt_rowstart_ptr, group_off_ptr,
        Ka, Nb,
        stride_am, stride_ak,
        stride_be, stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """C[T, Nb], per group  C_e = A_e[M_e, Ka] @ B_e[Ka, Nb].

        Row-tiles across all groups are flattened: program_id(0) indexes a
        precomputed (group, row_start) pair so variable group sizes need no
        host-side padding.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        g = tl.load(mt_group_ptr + pid_m)
        row_start = tl.load(mt_rowstart_ptr + pid_m)
        g_end = tl.load(group_off_ptr + g + 1)

        offs_m = row_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < g_end
        n_mask = offs_n < Nb

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, Ka, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < Ka
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptr + g * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                        mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            acc += tl.dot(a, b, input_precision="ieee")
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                 acc.to(c_ptr.dtype.element_ty),
                 mask=m_mask[:, None] & n_mask[None, :])

    @triton.autotune(configs=_ATB_CONFIGS, key=['Ka', 'Nb'])
    @triton.jit
    def _gmm_atb_kernel(
        a_ptr, b_ptr, c_ptr,
        group_off_ptr,
        Ka, Nb,
        stride_am, stride_ak,
        stride_bm, stride_bn,
        stride_ce, stride_ck, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """C[E, Ka, Nb], per group  C_e = A_e[M_e, Ka]^T @ B_e[M_e, Nb].

        Reduces over the (variable) rows of group e = program_id(0).
        """
        g = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_n = tl.program_id(2)
        row0 = tl.load(group_off_ptr + g)
        row1 = tl.load(group_off_ptr + g + 1)

        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = offs_k < Ka
        n_mask = offs_n < Nb

        acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
        for r0 in range(row0, row1, BLOCK_M):
            offs_m = r0 + tl.arange(0, BLOCK_M)
            m_mask = offs_m < row1
            # a loaded transposed: [BLOCK_K, BLOCK_M]
            a = tl.load(a_ptr + offs_k[:, None] * stride_ak + offs_m[None, :] * stride_am,
                        mask=k_mask[:, None] & m_mask[None, :], other=0.0)
            b = tl.load(b_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
                        mask=m_mask[:, None] & n_mask[None, :], other=0.0)
            acc += tl.dot(a, b, input_precision="ieee")
        tl.store(c_ptr + g * stride_ce + offs_k[:, None] * stride_ck + offs_n[None, :] * stride_cn,
                 acc.to(c_ptr.dtype.element_ty),
                 mask=k_mask[:, None] & n_mask[None, :])

    def _build_meta(group_sizes: torch.Tensor):
        """Group offsets + flattened row-tile → (group, row_start) map against the
        fixed _BM tiling.  Built with torch ops; one .item() sync for the grid size."""
        dev = group_sizes.device
        E = group_sizes.numel()
        group_off = torch.zeros(E + 1, device=dev, dtype=torch.int32)
        cs = torch.cumsum(group_sizes, 0).to(torch.int32)
        group_off[1:] = cs
        T = int(cs[-1].item()) if E > 0 else 0
        n_tiles = (group_sizes + _BM - 1) // _BM                       # [E]
        num_mt = int(n_tiles.sum().item())
        mt_group = torch.repeat_interleave(
            torch.arange(E, device=dev, dtype=torch.int32), n_tiles)   # [num_mt]
        # local tile index within each group: 0,1,..,n-1 repeated per group
        local = torch.arange(num_mt, device=dev, dtype=torch.int32)
        starts = torch.zeros(E, device=dev, dtype=torch.int32)
        if E > 0:
            starts[1:] = torch.cumsum(n_tiles, 0)[:-1].to(torch.int32)
        local = local - starts[mt_group.long()]
        mt_rowstart = group_off[mt_group.long()] + local * _BM         # [num_mt]
        return group_off, mt_group, mt_rowstart, T

    def _gmm_ab(a, b, meta, Nb):
        """a:[T,Ka], b:[E,Ka,Nb] → c:[T,Nb], c_e = a_e @ b_e."""
        group_off, mt_group, mt_rowstart, T = meta
        Ka = a.shape[1]
        c = torch.empty((T, Nb), device=a.device, dtype=a.dtype)
        num_mt = mt_group.numel()
        if num_mt == 0:
            return c
        grid = lambda META: (num_mt, triton.cdiv(Nb, META['BLOCK_N']))
        _gmm_ab_kernel[grid](
            a, b, c,
            mt_group, mt_rowstart, group_off,
            Ka, Nb,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1), b.stride(2),
            c.stride(0), c.stride(1),
            BLOCK_M=_BM,
        )
        return c

    def _gmm_atb(a, b, meta, E):
        """a:[T,Ka], b:[T,Nb] → c:[E,Ka,Nb], c_e = a_e^T @ b_e."""
        group_off, _, _, T = meta
        Ka, Nb = a.shape[1], b.shape[1]
        c = torch.empty((E, Ka, Nb), device=a.device, dtype=torch.float32)
        grid = lambda META: (E, triton.cdiv(Ka, META['BLOCK_K']), triton.cdiv(Nb, META['BLOCK_N']))
        _gmm_atb_kernel[grid](
            a, b, c,
            group_off,
            Ka, Nb,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1), c.stride(2),
        )
        return c

    class _GroupedLinear(torch.autograd.Function):
        """y_e = x_e @ W_e^T + b_e, with x sorted into contiguous groups.

        x : [T, K]   W : [E, N, K]   b : [E, N] or None   meta from _build_meta.
        Returns y : [T, N].
        """
        @staticmethod
        def forward(ctx, x, W, b, meta, row_group):
            E, N, K = W.shape
            # forward GEMM contracts K: B = W^T viewed as [E, K, N]
            y = _gmm_ab(x.contiguous(), W.transpose(1, 2).contiguous(), meta, N)
            if b is not None:
                y = y + b[row_group]
            ctx.save_for_backward(x, W, row_group)
            ctx.meta = meta
            ctx.has_bias = b is not None
            return y

        @staticmethod
        def backward(ctx, dy):
            x, W, row_group = ctx.saved_tensors
            E, N, K = W.shape
            meta = ctx.meta
            dy = dy.contiguous()
            # dx_e = dy_e @ W_e   (contract N): B = W as [E, N, K]
            dx = _gmm_ab(dy, W.contiguous(), meta, K)
            # dW_e = dy_e^T @ x_e  → [N, K]
            dW = _gmm_atb(dy, x.contiguous(), meta, E).to(W.dtype)
            db = None
            if ctx.has_bias:
                db = torch.zeros(E, N, device=dy.device, dtype=torch.float32)
                db.index_add_(0, row_group, dy.float())
                db = db.to(dy.dtype)
            return dx, dW, db, None, None

    def grouped_linear(x, W, b, meta, row_group):
        return _GroupedLinear.apply(x, W, b, meta, row_group)

    def grouped_mlp(x_sorted, gW1, gb1, gW2, gb2, group_sizes):
        """relu MLP over grouped tokens.

        x_sorted:[T,D]  gW1:[E,F,D] gb1:[E,F]  gW2:[E,D,F] gb2:[E,D]
        group_sizes:[E] (sum==T).  Returns [T,D].

        Runs in the autocast compute dtype when enabled (fp16/bf16 tensor cores).
        """
        if torch.is_autocast_enabled():
            cdt = torch.get_autocast_gpu_dtype()
            x_sorted = x_sorted.to(cdt)
            gW1, gb1, gW2, gb2 = gW1.to(cdt), gb1.to(cdt), gW2.to(cdt), gb2.to(cdt)
        meta = _build_meta(group_sizes)
        # per-row group id for bias gather / db scatter
        row_group = torch.repeat_interleave(
            torch.arange(group_sizes.numel(), device=x_sorted.device, dtype=torch.long),
            group_sizes,
        )
        h = grouped_linear(x_sorted, gW1, gb1, meta, row_group)
        h = torch.relu(h)
        y = grouped_linear(h, gW2, gb2, meta, row_group)
        return y

else:  # pragma: no cover
    def grouped_mlp(*args, **kwargs):
        raise RuntimeError("Triton unavailable; grouped_mlp should not be called.")
