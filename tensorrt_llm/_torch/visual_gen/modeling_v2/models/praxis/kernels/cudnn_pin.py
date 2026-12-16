"""cudnn conv fprop with a fixed engine config (engine id + knobs): the kernel, tile and split-K of the config
cudnn's heuristic picks at one shape, run at another shape (a larger M), without autotuning.

``F.conv3d`` lets cudnn's heuristic (mode A, first supported config) pick the engine per shape. A config's
per-output arithmetic (its K tiling, split and reduction order) does not depend on M, so running the config the
heuristic picks for a per-chunk shape over several chunks at once (frames stacked along the time axis of the
input, each chunk's window inside it) gives each output the bits it gets per chunk. Callers verify that bitwise
before using a pinned conv (``kernels/vae_fused._conv_chunked``).

Uses the cudnn frontend's Python graph API (``cudnn`` module, frontend >= 1.x); where it is missing nothing is
pinned and callers keep their per-chunk path.
"""
from __future__ import annotations

import torch
from torch import Tensor

try:
    import cudnn
except Exception:  # noqa: BLE001
    cudnn = None

_HANDLES: dict = {}


def available() -> bool:
    return cudnn is not None


def _handle(device: torch.device):
    key = device.index if device.index is not None else torch.cuda.current_device()
    h = _HANDLES.get(key)
    if h is None:
        with torch.cuda.device(key):
            h = cudnn.create_handle()
        _HANDLES[key] = h
    return h


def _cl_stride(shape) -> list:
    return list(torch.empty(shape, device="meta", memory_format=torch.channels_last_3d).stride())


def _graph(x_shape, x_stride, w: Tensor, y_shape, y_stride, device):
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT,
                      compute_data_type=cudnn.data_type.FLOAT, handle=_handle(device))
    X = g.tensor(name="X", dim=list(x_shape), stride=list(x_stride), data_type=cudnn.data_type.HALF)
    W = g.tensor(name="W", dim=list(w.shape), stride=list(w.stride()), data_type=cudnn.data_type.HALF)
    Y = g.conv_fprop(image=X, weight=W, padding=[0, 0, 0], stride=[1, 1, 1], dilation=[1, 1, 1],
                     compute_data_type=cudnn.data_type.FLOAT)
    Y.set_output(True).set_dim(list(y_shape)).set_stride(list(y_stride)).set_data_type(cudnn.data_type.HALF)
    g.validate()
    g.build_operation_graph()
    return g, X, W, Y


def heuristic_configs(x_shape, w: Tensor, count: int = 4) -> list:
    """The first ``count`` buildable engine configs ``(engine_id, knobs)`` of cudnn's mode-A heuristic for a
    stride-1, unpadded fp16 conv of a channels-last ``x_shape`` input with weight ``w`` (channels-last), fp32
    compute: what ``F.conv3d`` runs at that shape is the first of them."""
    y_shape = [x_shape[0], w.shape[0]] + [x_shape[i] - w.shape[i] + 1 for i in (2, 3, 4)]
    g, *_ = _graph(x_shape, _cl_stride(x_shape), w, y_shape, _cl_stride(y_shape), w.device)
    g.create_execution_plans([cudnn.heur_mode.A])
    try:
        g.check_support()
    except Exception:  # noqa: BLE001  (some configs unsupported; the buildable ones are kept below)
        pass
    out = []
    for i in range(g.get_execution_plan_count()):
        if len(out) == count:
            break
        try:
            g.build_plan_at_index(i)
            out.append(g.get_engine_and_knobs_at_index(i))
        except Exception:  # noqa: BLE001
            continue
    return out


_KNOBS: dict = {}   # knob name (TILE_SIZE, STAGES, ...) -> the frontend's knob_type


def _knob_types(x_shape, w: Tensor) -> dict:
    """The frontend's knob_type enums by name, read off the heuristic's engine configs (once)."""
    if not _KNOBS:
        y_shape = [x_shape[0], w.shape[0]] + [x_shape[i] - w.shape[i] + 1 for i in (2, 3, 4)]
        g, *_ = _graph(x_shape, _cl_stride(x_shape), w, y_shape, _cl_stride(y_shape), w.device)
        g.create_execution_plans([cudnn.heur_mode.A])
        try:
            g.check_support()
        except Exception:  # noqa: BLE001
            pass
        for i in range(g.get_execution_plan_count()):
            try:
                g.build_plan_at_index(i)
                _, knobs = g.get_engine_and_knobs_at_index(i)
            except Exception:  # noqa: BLE001
                continue
            for k in knobs:
                _KNOBS.setdefault(str(k).split(".")[-1], k)
    return _KNOBS


def named_config(x_shape, w: Tensor, engine_id: int, knobs: dict) -> tuple:
    """``(engine_id, {knob_type: value})`` from knob names (``TILE_SIZE``, ``SPLIT_K_SLC``, ...): the frontend's
    ``knob_type`` enum where it is exported, else the enums read off the heuristic's configs at ``x_shape``."""
    kt = getattr(cudnn, "knob_type", None)
    out = {}
    for name, value in knobs.items():
        k = getattr(kt, name, None) if kt is not None else None
        if k is None:
            k = _knob_types(x_shape, w).get(name)
        if k is None:
            raise ValueError(f"cudnn_pin: no knob {name} in this frontend")
        out[k] = int(value)
    return int(engine_id), out


def xmma_config(x_shape, w: Tensor, tile_size: int, stages: int, idx_mode: int, tilek: int) -> tuple:
    """Engine 22 (cudnn's precompiled sm80 xmma implicit-GEMM fprop, no split-K) with these knobs: TILE_SIZE picks the
    CTA tile (e.g. 0 128x128, 1 128x64, 3 256x128, 4 256x64, 6 128x256), TILEK the K chunk (0: 32, 1: 64)."""
    kt = _knob_types(x_shape, w)
    return (22, {kt["TILE_SIZE"]: tile_size, kt["STAGES"]: stages, kt["IDX_MODE"]: idx_mode, kt["TILEK"]: tilek,
                 kt["SPECFILT"]: 0})


class SplitPinnedConv:
    """``y = conv3d(x, w)`` (as :class:`PinnedConv`) as convs over output-channel slices: part ``(o, p, engine)``
    computes ``y[:, o:o + p]`` from the weight view ``w[o:o + p]`` with a fixed engine config, writing its slice of
    the one channels-last ``y`` (a strided output descriptor). Each output's arithmetic is its part's kernel's: with
    the K chunking of the unsplit conv's kernel the bits are its (callers verify that bitwise). Cudnn's precompiled
    tiles pad a Cout of 320 to 384 (3 x 128); 256 + 64 runs two exact tiles. Built once (at warmup); capturable."""

    def __init__(self, x_shape, w: Tensor, parts, device: torch.device):
        self.y_shape = [x_shape[0], w.shape[0]] + [x_shape[i] - w.shape[i] + 1 for i in (2, 3, 4)]
        self.x_shape = list(x_shape)
        y_stride = _cl_stride(self.y_shape)
        self.parts = []
        ws = 0
        for o, p, (engine_id, knobs) in parts:
            g, X, W, Y = _graph(x_shape, _cl_stride(x_shape), w[o:o + p], [x_shape[0], p] + self.y_shape[2:],
                                y_stride, device)
            g.create_execution_plan(engine_id, knobs)
            g.check_support()
            g.build_plans()
            ws = max(ws, int(g.get_workspace_size()))
            self.parts.append((o, p, g, X, W, Y))
        if sum(p for _, p, *_ in self.parts) != w.shape[0]:
            raise ValueError("split pinned conv: parts do not cover the output channels")
        self.ws = ws
        self.name = " + ".join(f"[{o}:{o + p}]" for o, p, *_ in self.parts)

    def __call__(self, x: Tensor, w: Tensor) -> Tensor:
        if list(x.shape) != self.x_shape or not x.is_contiguous(memory_format=torch.channels_last_3d):
            raise ValueError("split pinned conv: input shape or layout differs from the built one")
        y = torch.empty(self.y_shape, device=x.device, dtype=torch.float16, memory_format=torch.channels_last_3d)
        ws = torch.empty(max(1, self.ws), device=x.device, dtype=torch.uint8)
        h = _handle(x.device)
        cudnn.set_stream(handle=h, stream=torch.cuda.current_stream(x.device).cuda_stream)
        for o, p, g, X, W, Y in self.parts:
            g.execute({X: x, W: w[o:o + p], Y: y[:, o:o + p]}, ws, handle=h)
        return y


class PinnedConv:
    """``y = conv3d(x, w)`` (fp16, channels-last, fp32 compute, no bias) at one input shape with a fixed engine
    config. Built once (at warmup); calls run on the current stream with a workspace from torch's allocator, so
    they are capturable in a CUDA graph and sync-free."""

    def __init__(self, x_shape, w: Tensor, engine, device: torch.device):
        self.y_shape = [x_shape[0], w.shape[0]] + [x_shape[i] - w.shape[i] + 1 for i in (2, 3, 4)]
        self.x_shape = list(x_shape)
        self.g, self.X, self.W, self.Y = _graph(x_shape, _cl_stride(x_shape), w, self.y_shape,
                                                _cl_stride(self.y_shape), device)
        engine_id, knobs = engine
        self.g.create_execution_plan(engine_id, knobs)
        self.g.check_support()
        self.g.build_plans()
        self.ws = int(self.g.get_workspace_size())
        self.name = f"eng{engine_id} {knobs}"

    def __call__(self, x: Tensor, w: Tensor) -> Tensor:
        if list(x.shape) != self.x_shape or not x.is_contiguous(memory_format=torch.channels_last_3d):
            raise ValueError("pinned conv: input shape or layout differs from the built one")
        y = torch.empty(self.y_shape, device=x.device, dtype=torch.float16, memory_format=torch.channels_last_3d)
        ws = torch.empty(max(1, self.ws), device=x.device, dtype=torch.uint8)
        h = _handle(x.device)
        cudnn.set_stream(handle=h, stream=torch.cuda.current_stream(x.device).cuda_stream)
        self.g.execute({self.X: x, self.W: w, self.Y: y}, ws, handle=h)
        return y
