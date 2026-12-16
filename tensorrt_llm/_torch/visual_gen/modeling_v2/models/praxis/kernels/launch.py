"""Fast launch of the recipe's Triton kernels: the cached CompiledKernel, launched directly.

``kernel[grid](*args, **constexprs)`` (Triton's JIT launcher) binds and specializes every argument in
Python on every call: ~12 us of host time of a ~20 us op dispatch, and the eager DiT forward is partly
launch-bound. :class:`FastKernel` keeps, per specialization, the CompiledKernel the JIT returned on its
first launch and launches that same binary through its runner afterwards (~6 us less per launch). It
never compiles anything itself, so its launches run exactly the binary the JIT launch would run.

The cache key is a refinement of Triton 3.x's specialization (runtime/jit.py ``create_function_from_
signature``; ``native_specialize_impl``):
  * the current device, the constexpr values (positional, in signature order) and the launch options
    fixed per FastKernel (num_warps, enable_fp_fusion, ...);
  * each pointer's dtype; the fast path requires every pointer 16-byte aligned (the JIT then marks
    each one so); a call with any unaligned pointer takes the JIT launch;
  * each int argument that Triton specializes (not do_not_specialize): ``v == 1`` and ``v % 16``;
  * every int in int32 range (the JIT types it i32) and every float a Python float (fp32); anything
    else takes the JIT launch.
Two calls with the same key therefore get the same Triton specialization, hence the same binary;
tests/check_praxis.py (and experiments/czeo/fast_launch_bench.py) check that the JIT's own
lookup returns the cached kernel (``verify``).

Arguments are passed as the JIT passes them (every runtime argument in signature order, trailing
constexprs omitted: the launcher skips constexpr slots, including an int Triton specialized to the
constant 1). Requirements checked at construction: constexpr parameters trail the runtime ones, no
type annotations on runtime parameters, no do_not_specialize on pointers. The launch uses the current
device's current raw stream, allocates nothing and never syncs, so it stays CUDA-graph capturable.
Triton launch hooks (knobs.runtime.launch_enter_hook / launch_exit_hook; observers such as proton, never
part of the kernel's math) disable caching: a kernel is cached only while both are None or empty
HookChains (Triton 3.8's default), where the JIT's calls to them do nothing.
"""
from __future__ import annotations

import operator
from functools import reduce

import torch
from triton import knobs

__all__ = ["FastKernel", "instances", "no_launch_hooks", "set_enabled", "set_verify"]

_ALL: list = []
_ENABLED = [True]
_VERIFY = [False]


def set_enabled(flag: bool) -> None:
    """Benchmarks / tests: False sends every launch through the JIT launcher (main's path)."""
    _ENABLED[0] = bool(flag)


def set_verify(flag: bool) -> None:
    """Tests: True makes every cached launch of every FastKernel assert that the JIT's own lookup for the
    same arguments returns the cached CompiledKernel (the same binary)."""
    _VERIFY[0] = bool(flag)


def _empty(hook) -> bool:
    # Triton 3.8 keeps a HookChain (a list of callables, empty by default) in each knob; older ones None
    return hook is None or (type(hook).__name__ == "HookChain" and not hook.calls)


def no_launch_hooks() -> bool:
    """True while Triton's launch enter / exit hooks are unset or empty chains (calling them is a no-op)."""
    return _empty(knobs.runtime.launch_enter_hook) and _empty(knobs.runtime.launch_exit_hook)


def instances() -> list:
    """Every FastKernel built so far (stats and verify switches for tests and benchmarks)."""
    return list(_ALL)


_I32_MIN = -(2 ** 31)
_I32_MAX = 2 ** 31 - 1
_get_device = torch._C._cuda_getDevice
_raw_stream = torch._C._cuda_getCurrentRawStream
_data_ptr = torch.Tensor.data_ptr
_dtype = operator.attrgetter("dtype")
_or = operator.or_
_mod16 = (16).__rmod__     # v -> v % 16
_is1 = (1).__eq__          # v -> v == 1


def _getter(idx: list[int]):
    if not idx:
        return lambda a: ()
    if len(idx) == 1:
        i = idx[0]
        return lambda a: (a[i],)
    return operator.itemgetter(*idx)


class FastKernel:
    """``FastKernel(jit_fn, kinds, **options)(grid, args, constexprs)``.

    kinds: one letter per runtime parameter in signature order (spaces ignored): ``p`` tensor, ``i``
    Python int, ``f`` Python float. args: the runtime arguments; constexprs: the values of the trailing
    constexpr parameters, in signature order (a tuple). options: Triton launch options, fixed.
    """

    def __init__(self, fn, kinds: str, **options):
        params = list(fn.params)
        n_rt = sum(1 for p in params if not p.is_constexpr)
        if any(p.is_constexpr for p in params[:n_rt]):
            raise ValueError(f"{fn}: constexpr parameters must follow the runtime parameters")
        kinds = kinds.replace(" ", "")
        if len(kinds) != n_rt or set(kinds) - set("pif"):
            raise ValueError(f"{fn}: kinds {kinds!r} do not match its {n_rt} runtime parameters")
        for p, k in zip(params[:n_rt], kinds):
            if (p.annotation_type or p.is_const or p.do_not_specialize_on_alignment
                    or (k != "i" and p.do_not_specialize)):
                raise ValueError(f"{fn}: parameter {p.name} has a specialization FastKernel does not model")
        self.fn = fn
        self.names = tuple(p.name for p in params[n_rt:])
        self.options = dict(options)
        ptrs = _getter([i for i, k in enumerate(kinds) if k == "p"])
        sints = _getter([i for i, (p, k) in enumerate(zip(params, kinds)) if k == "i" and not p.do_not_specialize])
        ints = _getter([i for i, k in enumerate(kinds) if k == "i"])
        flts = [i for i, k in enumerate(kinds) if k == "f"]
        has_sints, has_ints = any(k == "i" and not p.do_not_specialize for p, k in zip(params, kinds)), "i" in kinds

        # the per-call work, specialized at construction (the launch path is host-bound: keep it short)
        if has_sints:
            def key(args, constexprs):
                s = sints(args)
                return (_get_device(), constexprs, tuple(map(_dtype, ptrs(args))), tuple(map(_is1, s)),
                        tuple(map(_mod16, s)))
        else:
            def key(args, constexprs):
                return (_get_device(), constexprs, tuple(map(_dtype, ptrs(args))))

        def plain(args) -> bool:
            """Every int in int32 range, every float a Python float, every pointer 16-byte aligned."""
            if has_ints:
                v = ints(args)
                if min(v) < _I32_MIN or max(v) > _I32_MAX:
                    return False
            for i in flts:
                if type(args[i]) is not float:
                    return False
            return not (reduce(_or, map(_data_ptr, ptrs(args))) & 15)

        self.key = key
        self._plain = plain
        self.cache: dict = {}
        self.verify = False    # tests: on every cached launch, assert the JIT would pick the same kernel
        self.n_fast = 0        # launch counts (cached runner / JIT launcher)
        self.n_jit = 0
        _ALL.append(self)

    def jit(self, grid, args, constexprs: tuple):
        """The plain JIT launch; returns its CompiledKernel."""
        return self.fn[grid](*args, **dict(zip(self.names, constexprs)), **self.options)

    def __call__(self, grid, args, constexprs: tuple) -> None:
        key = self.key(args, constexprs)
        entry = self.cache.get(key)
        plain = self._plain(args)
        if entry is not None and plain and _ENABLED[0]:
            self.n_fast += 1
            run, function, metadata, ck = entry
            if self.verify or _VERIFY[0]:
                self._check(grid, args, constexprs, ck)
            n = len(grid)
            if n == 1:
                run(grid[0], 1, 1, _raw_stream(key[0]), function, metadata, None, None, None, *args)
            else:
                run(grid[0], grid[1], grid[2] if n > 2 else 1, _raw_stream(key[0]), function, metadata,
                    None, None, None, *args)
            return
        self.n_jit += 1
        ck = self.jit(grid, args, constexprs)
        if entry is None and plain and ck is not None and no_launch_hooks():
            self.cache[key] = (ck.run, ck.function, ck.packed_metadata, ck)

    def _check(self, grid, args, constexprs, ck) -> None:
        ref = self.fn.run(*args, grid=grid, warmup=True, **dict(zip(self.names, constexprs)), **self.options)
        if ref is not ck:
            raise AssertionError(f"{self.fn}: the JIT picks another kernel than the cached one for this call")
