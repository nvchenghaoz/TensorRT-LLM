# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 window-joint sampler: float64 time grid, seeded CPU noise, text guidance and the Euler loop.

Noising is ``x_t = (1 - t) * x0 + t * eps`` and the models predict the velocity ``v = eps - x0``. One Euler
step is ``x + dt * v`` with a negative Python-float ``dt``. The window holds the context chunks and the
chunk being served, all denoised together, video and actions.
"""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

# The video noise and the action noise use separate generators.
VIDEO_SALT = 0
ACTION_SALT = 1
_SEED_MASK = 0x7FFFFFFFFFFFFFFF


class Velocity(Protocol):
    """Velocities of the window state at time ``t_cur`` under the text condition ``text``.

    ``x_video`` is the ``[1, C, frames, h, w]`` float32 video state and ``x_action`` the ``[frames, A]`` float32
    action state. Returns the float32 video and action velocities in those shapes; ``decode=False`` skips the
    video (None) and ``act=False`` skips the actions (None).
    """

    def __call__(
        self,
        text: torch.Tensor,
        x_video: torch.Tensor,
        x_action: torch.Tensor,
        t_cur: float,
        decode: bool,
        act: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]: ...


TraceFn = Callable[[str, torch.Tensor], None]


def _check_shift(shift: float) -> None:
    if not (math.isfinite(shift) and shift > 0.0):
        raise ValueError(f"t_shift must be a finite float > 0, got {shift!r}")


@dataclass(frozen=True)
class SamplerSettings:
    """Sampler recipe of one call; ``cfg_scale`` guides the actions and ``cfg_video_scale`` the video.

    A guidance scale of 1.0 turns that guidance off; with both at 1.0 a step makes one pass.
    """

    num_steps: int = 2
    t_shift: float = 12.5
    cfg_scale: float = 1.0
    cfg_video_scale: float = 4.0

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
        _check_shift(self.t_shift)
        for name, value in (
            ("cfg_scale", self.cfg_scale),
            ("cfg_video_scale", self.cfg_video_scale),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")

    @property
    def guided(self) -> bool:
        """Whether a step makes the second, unguided pass."""
        return not (self.cfg_scale == 1.0 and self.cfg_video_scale == 1.0)


# Shifts at which the reference formula stays finite, at most 1 and non-increasing at any step
# count; the published recipes use 1.0 and 12.5.
_REFERENCE_SHIFTS = (2.0**-20, 2.0**20)


def window_time_grid(*, num_steps: int, shift: float = 1.0) -> list[float]:
    """Descending float64 grid from 1 to 0: ``u = linspace(1, 0)`` warped by ``s * u / (1 + (s - 1) * u)``.

    The end points are exactly 1 and 0. For shifts in ``[2**-20, 2**20]`` the interior knots are the
    reference formula's, bit for bit; outside it they are ``s / (s + (1 - u) / u)``, which stays finite,
    at most 1 and non-increasing for every finite ``s > 0``.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    _check_shift(shift)
    ts = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    if shift != 1.0:
        u = ts[1:-1]
        if _REFERENCE_SHIFTS[0] <= shift <= _REFERENCE_SHIFTS[1]:
            ts[1:-1] = shift * u / (1.0 + (shift - 1.0) * u)
        else:
            s = torch.tensor(shift, dtype=torch.float64)
            ts[1:-1] = s / (s + (1.0 - u) / u)
    return [float(t) for t in ts]


def noise_seed(seed: int, salt: int) -> int:
    """Generator seed of a noise stream: ``(seed * 1000003 + salt) & (2**63 - 1)``."""
    return (int(seed) * 1000003 + int(salt)) & _SEED_MASK


def seeded_normal(*, shape: Sequence[int], seed: int, salt: int) -> torch.Tensor:
    """Float32 standard normal CPU noise drawn from the generator seeded :func:`noise_seed`."""
    generator = torch.Generator().manual_seed(noise_seed(seed, salt))
    return torch.randn(tuple(shape), generator=generator)


def guidance_combine(*, cond: torch.Tensor, uncond: torch.Tensor, scale: float) -> torch.Tensor:
    """``v_u + scale * (v_c - v_u)`` in float32; scale 1.0 returns ``cond`` untouched to keep its bits."""
    if float(scale) == 1.0:
        return cond
    return uncond.float() + float(scale) * (cond.float() - uncond.float())


Passes = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
_State = tuple[torch.Tensor, torch.Tensor, float]


def _both(
    parts: tuple[torch.Tensor | None, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor]:
    video, action = parts
    if video is None or action is None:
        raise ValueError("the guided pass must return the video and the action velocity")
    return video, action


def _passes_in_sequence(
    *,
    velocity: Velocity,
    trace: TraceFn | None,
    step: int,
    state: _State,
    text: torch.Tensor,
    text_uncond: torch.Tensor | None,
    uncond_parts: tuple[bool, bool],
) -> Passes:
    """The guided pass, then the unguided one when the step is guided."""
    xv, xa, t_cur = state
    if trace is not None:
        trace("pass.marker", torch.tensor([step, 0]))
    v, a = _both(velocity(text, xv, xa, t_cur, True))
    if text_uncond is None:
        return v, a, None, None
    if trace is not None:
        trace("pass.marker", torch.tensor([step, 1]))
    decode_uncond, act_uncond = uncond_parts
    v_u, a_u = velocity(text_uncond, xv, xa, t_cur, decode_uncond, act=act_uncond)
    return v, a, v_u, a_u


def _passes_batched(
    *,
    velocity: Velocity,
    state: _State,
    text: torch.Tensor,
    text_uncond: torch.Tensor,
    uncond_parts: tuple[bool, bool],
    uncond_later: bool = True,
) -> Passes:
    """Both passes of a guided step at once through ``velocity.pair`` (the same velocities as
    :func:`_passes_in_sequence`, the towers run the two passes as one batch). ``uncond_later=False``:
    no later step of the call runs the unguided pass (a hint for what the model keeps; the same
    velocities)."""
    xv, xa, t_cur = state
    decode_uncond, act_uncond = uncond_parts
    if uncond_later:
        v, a, v_u, a_u = velocity.pair(text, text_uncond, xv, xa, t_cur, decode_uncond, act_uncond)  # type: ignore[attr-defined]
    else:
        v, a, v_u, a_u = velocity.pair(text, text_uncond, xv, xa, t_cur, decode_uncond, act_uncond,  # type: ignore[attr-defined]
                                       rows_uncond=False)
    if v is None or a is None:
        raise ValueError("the guided pass must return the video and the action velocity")
    return v, a, v_u, a_u


def _last_step_actions(
    *,
    velocity: Velocity,
    state: _State,
    text: torch.Tensor,
    text_uncond: torch.Tensor | None,
    uncond_parts: tuple[bool, bool],
    batched: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The action velocities of the last step when nothing reads its video velocity.

    The last step's video velocity (guided and unguided) feeds only the returned video state, and
    the unguided pass reaches the actions only when ``act_uncond`` (``cfg_scale`` not 1). So: the
    guided pass without its decoder tower; the unguided pass only when its actions are read, also
    without its decoder (batched with the guided pass through ``velocity.pair`` when available, as
    the full step runs it).
    """
    xv, xa, t_cur = state
    _, act_uncond = uncond_parts
    if text_uncond is not None and act_uncond:
        if batched:
            _, a, _, a_u = velocity.pair(  # type: ignore[attr-defined]
                text, text_uncond, xv, xa, t_cur, False, True, decode=False
            )
        else:
            _, a = velocity(text, xv, xa, t_cur, False)
            _, a_u = velocity(text_uncond, xv, xa, t_cur, False, act=True)
        if a is None or a_u is None:
            raise ValueError("the last step's passes must return the action velocities")
        return a, a_u
    _, a = velocity(text, xv, xa, t_cur, False)
    if a is None:
        raise ValueError("the guided pass must return the action velocity")
    return a, None


def sample_window_joint(
    *,
    velocity: Velocity,
    noise_video: torch.Tensor,
    noise_action: torch.Tensor,
    settings: SamplerSettings,
    text: torch.Tensor,
    text_uncond: torch.Tensor | None,
    trace: TraceFn | None = None,
    steps: Iterable[int] | None = None,
    need_video: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Integrate the video and the action noise of the whole window from t = 1 to t = 0.

    A guided step makes a second, unguided pass with ``text_uncond`` that computes only what a guidance scale
    reads: its video with ``cfg_video_scale`` not 1, its actions with ``cfg_scale`` not 1. A trace keeps both
    parts. Without ``need_video`` (and without a trace), the last update computes only the actions: their
    values are the same, since an update's actions read the video state before it. The unguided pass then
    runs only when its actions are read. A velocity with a ``pair`` method runs a guided step's two passes
    as one batch (the same velocities).

    Args:
        velocity: The model velocity of the window (see :class:`Velocity`).
        noise_video: ``[1, C, frames, h, w]`` float32 video noise at t = 1.
        noise_action: ``[frames, A]`` float32 action noise at t = 1.
        settings: Steps, time shift and guidance scales.
        text: ``[1, S, D]`` states of the prompt.
        text_uncond: ``[1, S', D]`` states of the blank caption; required when ``settings.guided``.
        trace: Called with named intermediate tensors (time grid, guidance inputs and outputs).
        steps: Yields the index of each Euler update, ``0`` to ``settings.num_steps - 1``,
            before the update runs, such as a profiler's step iterator; None enumerates them.
        need_video: Return the video state; False returns None in its place.

    Returns:
        The video (or None) and the action state at t = 0, in the shapes and dtypes of the noise.
    """
    guided = settings.guided
    if guided and text_uncond is None:
        raise ValueError("text guidance needs the encoded blank caption")

    num_steps = settings.num_steps
    grid = window_time_grid(num_steps=num_steps, shift=settings.t_shift)
    if trace is not None:
        trace("sampler.time_grid", torch.tensor(grid, dtype=torch.float64))
    uncond_parts = (
        trace is not None or float(settings.cfg_video_scale) != 1.0,
        trace is not None or float(settings.cfg_scale) != 1.0,
    )
    uncond_text = text_uncond if guided else None
    xv, xa = noise_video, noise_action
    # A velocity with ``pair`` runs a guided step's two passes as one batch; a trace keeps the
    # passes in sequence (its pass markers sit between them).
    batched = uncond_text is not None and trace is None and hasattr(velocity, "pair")
    skip_last = not need_video and trace is None
    done = 0
    for step in range(num_steps) if steps is None else steps:
        if done == num_steps or step != done:
            raise ValueError(
                f"steps must yield the Euler update indices 0 to {num_steps - 1} in order; "
                f"update {done} got {step!r}"
            )
        t_cur, t_next = grid[step], grid[step + 1]
        if skip_last and step == num_steps - 1:
            a, a_u = _last_step_actions(
                velocity=velocity,
                state=(xv, xa, t_cur),
                text=text,
                text_uncond=uncond_text,
                uncond_parts=uncond_parts,
                batched=batched,
            )
            if a_u is not None:
                a = guidance_combine(cond=a, uncond=a_u, scale=settings.cfg_scale)
            xa = xa + (t_next - t_cur) * a
            xv = None
            done += 1
            continue
        if batched:
            # whether a later step runs the unguided pass: any full step after this one, or a skipped
            # last step that still reads the unguided actions
            last = num_steps - 1
            uncond_later = step + 1 < last or (
                step + 1 == last and (not skip_last or uncond_parts[1])
            )
            v, a, v_u, a_u = _passes_batched(
                velocity=velocity,
                state=(xv, xa, t_cur),
                text=text,
                text_uncond=uncond_text,
                uncond_parts=uncond_parts,
                uncond_later=uncond_later,
            )
        else:
            v, a, v_u, a_u = _passes_in_sequence(
                velocity=velocity,
                trace=trace,
                step=step,
                state=(xv, xa, t_cur),
                text=text,
                text_uncond=uncond_text,
                uncond_parts=uncond_parts,
            )
        for kind, cond, uncond, scale in (
            ("video", v, v_u, settings.cfg_video_scale),
            ("action", a, a_u, settings.cfg_scale),
        ):
            if uncond is None:
                continue
            out = guidance_combine(cond=cond, uncond=uncond, scale=scale)
            if trace is not None:
                trace(f"cfg_combine.{kind}.cond", cond)
                trace(f"cfg_combine.{kind}.uncond", uncond)
                trace(f"cfg_combine.{kind}.out", out)
            if kind == "video":
                v = out
            else:
                a = out
        dt = t_next - t_cur
        xv = xv + dt * v
        xa = xa + dt * a
        done += 1
    if done != num_steps:
        raise ValueError(f"steps yielded {done} Euler updates; the recipe has {num_steps}")
    return xv, xa


__all__ = [
    "ACTION_SALT",
    "VIDEO_SALT",
    "SamplerSettings",
    "TraceFn",
    "Velocity",
    "guidance_combine",
    "noise_seed",
    "sample_window_joint",
    "seeded_normal",
    "window_time_grid",
]
