# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Prefix-tokenization cache for ``DefaultInputProcessor``.

In multi-turn serving each prompt is usually the previous prompt plus a small
delta, so re-tokenizing the whole prompt every turn is wasted work. This cache
remembers the token ids of recent prompts and, when a new prompt keeps a cached
one up to its re-tokenization point, tokenizes only the tail and splices it onto
the cached ids. The re-tokenization point lies ``overlap`` tokens before the end
of the cached prompt, so the new prompt may also rewrite that end, as a chat
template does when the previous turn's generation prefix is replaced by the
response.
Agentic clients also rewrite the end of the history between turns (a trimmed
tool result, a replaced last message), so a prompt that diverges from a cached
one before its re-tokenization point is spliced at a checkpoint of the cached
prompt: the last one that has another checkpoint after it inside their longest
common prefix.

Tokenizing a tail in isolation is not generally identical to tokenizing the
whole prompt, because BPE merges can straddle the split. The cache therefore
backs off ``overlap`` tokens from the end of the cached prefix (or, for a
diverging prompt, at least ``checkpoint_tokens`` tokens from the divergence),
re-tokenizes from there, and accepts the splice only if the first ``resync``
re-tokenized ids equal the cached ids over the same span (for a diverging
prompt, over the whole span up to the next checkpoint, which must also start a
re-tokenized token). Otherwise the prompt is tokenized in full. Tokenizers that alter
every text they are called on, such as those whose normalizer prepends a
``▁``, are probed for once when the cache is created and get no cache.

Off by default; enable with the ``enable_tokenization_cache`` LLM argument.
Each ``DefaultInputProcessor`` owns its own cache, so cached ids are never
shared across tokenizers. Sizing knobs, eligibility rules, and measured effect
are documented in ``docs/source/features/prefix-tokenization-cache.md``.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import os
import threading
import unicodedata
from array import array
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, ClassVar, Iterator, Mapping, NamedTuple, Protocol, Sequence

from ..logger import logger

__all__ = [
    "OffsetTokenizer",
    "PrefixTokenCache",
    "PrefixTokenCacheConfig",
    "RouteFailed",
    "create_prefix_token_cache",
    "tokenization_routing_key",
]

# Log the hit rate every this many cache-eligible requests, so an operator can
# see whether the cache is doing anything without reading its counters.
LOG_EVERY_REQUESTS = 1000
# Agentic prompts share a system/tool preamble that can run to tens of thousands
# of characters, so entries in one bucket cannot be told apart by their start.
# Each entry keeps the PROBE_CHARS characters before its re-tokenization point; a
# candidate is only compared in full when the incoming text has that probe at the
# same position.
PROBE_CHARS = 256
# Block size, in characters, of the coarse scan for the first differing
# character of two prompts.
_COMPARE_BLOCK_CHARS = 4096
# Most recently added entries of a bucket that a diverging prompt is compared
# with in full. Prompts that share a long preamble and then diverge (one
# document, many questions) all land in one bucket, and each comparison scans
# the whole preamble, so an unbounded scan costs milliseconds per prompt once
# the bucket holds hundreds of them.
DIVERGENT_CANDIDATES = 16

# Parallel tail tokenization. For a tokenizer whose shape makes a cut at
# "U+0020 after a non-space, non-digit, non-CJK character" exact (see
# ``_space_cut_gate``), ``ids(text) == ids(text[:cut]) + ids(text[cut:])`` at
# every such cut. ``PrefixTokenCache._tokenize_tail`` then cuts a long tail (or
# a missed prompt) into up to PARALLEL_MAX_PIECES // texts-in-flight pieces of
# at least PARALLEL_PIECE_CHARS, searching up to PARALLEL_CUT_SEARCH chars past
# each nominal cut, and encodes them with ONE ``backend_tokenizer.encode_batch``
# call, which releases the GIL and runs the pieces on the backend's thread pool.
# Offsets are read lazily (``_PieceOffsets``): the cache reads only the few it
# splits at.
PARALLEL_PIECE_CHARS = 1024
PARALLEL_CUT_SEARCH = 256
PARALLEL_MAX_PIECES = 8
# Byte-level BPE split patterns, as in tokenizer.json, for which a cut at a
# U+0020 whose previous character is not whitespace, a \p{N} digit or CJK/kana
# is a pre-token boundary that depends on neither side's other characters:
# none has a lookbehind or anchor, and a space can only start a match or sit
# inside an all-whitespace match. Digit runs group in threes from their left
# end and CJK runs are isolated whole, so the cut never lands in or right
# after one. The DeepSeek-V3 family (DeepSeek-V3, R1, V4) uses this set.
_DEEPSEEK_V3_SPLIT_PATTERNS = (
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
    "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
)
_CUT_SAFE_SPLIT_SEQUENCES = (_DEEPSEEK_V3_SPLIT_PATTERNS,)
# Text the gates tokenize: words, punctuation runs, digits, CJK and kana, an
# added-token-like marker, accents, an emoji, newlines and runs of spaces.
_GATE_PROBE = (
    "Alpha beta,  gamma\t delta 12345 x中文 y こん z.  "
    "<|end|> été \U0001f600 ok\n\n  next (paren) 'quote' end"
)

# The conversation the prompt being tokenized belongs to, if the caller knows it.
_ROUTING_KEY: ContextVar[str | None] = ContextVar("tokenization_routing_key", default=None)


@contextlib.contextmanager
def tokenization_routing_key(key: str | None) -> Iterator[None]:
    """Tag the prompts tokenized in this block with conversation ``key``.

    A cache with a ``route`` hands such prompts to the process that caches that
    conversation.
    """
    token = _ROUTING_KEY.set(key)
    try:
        yield
    finally:
        _ROUTING_KEY.reset(token)


class RouteFailed(Exception):
    """``PrefixTokenCache.route`` could not get the ids from the owning process."""


class OffsetTokenizer(Protocol):
    """The subset of the HF fast-tokenizer call interface the cache relies on."""

    def __call__(
        self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> Mapping[str, Sequence]: ...


@dataclass(frozen=True)
class PrefixTokenCacheConfig:
    """Tunables for :class:`PrefixTokenCache`.

    The sizing fields have env overrides (see ``ENV_VARS``); ``overlap``,
    ``resync`` and ``checkpoint_tokens`` are correctness internals and do not.
    """

    max_entries: int = 512
    # Total characters of cached prompt text. The cached ids are int32, about
    # one byte per character of English text, so this bounds host memory to
    # roughly twice this many bytes.
    max_total_chars: int = 64 * 1024 * 1024
    # Prompts shorter than this are tokenized normally and never cached. Also
    # the number of leading characters entries are bucketed by, so a lookup does
    # not scan every entry.
    min_chars: int = 4096
    # Tokens to back off from the end of the cached prefix before re-tokenizing.
    overlap: int = 64
    # Re-tokenized ids that must equal the cached ids for the splice to be used.
    resync: int = 32
    # Spacing, in tokens, of the split points a diverging prompt can be spliced
    # at. A split is used only when the next checkpoint still lies inside the
    # common prefix, so it must exceed ``resync``.
    checkpoint_tokens: int = 256

    ENV_VARS: ClassVar[dict[str, str]] = {
        "max_entries": "TLLM_PREFIX_TOKEN_CACHE_ENTRIES",
        "max_total_chars": "TLLM_PREFIX_TOKEN_CACHE_MAX_CHARS",
        "min_chars": "TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS",
    }

    def __post_init__(self) -> None:
        if self.checkpoint_tokens <= self.resync:
            raise ValueError(
                f"checkpoint_tokens ({self.checkpoint_tokens}) must exceed resync ({self.resync})"
            )

    @classmethod
    def from_env(cls) -> PrefixTokenCacheConfig:
        """Build a config from the environment.

        Raises:
            ValueError: if an override is not a positive integer.
        """
        overrides: dict[str, int] = {}
        for field_name, env_var in cls.ENV_VARS.items():
            raw = os.environ.get(env_var)
            if raw is None:
                continue
            if not raw.isdigit() or int(raw) == 0:
                raise ValueError(f"{env_var} must be a positive integer, got {raw!r}")
            overrides[field_name] = int(raw)
        return cls(**overrides)


@dataclass(slots=True, frozen=True)
class _Entry:
    text: str
    ids: array  # int32
    # Every prompt that keeps ``text[:split_char]`` is re-tokenized from the same
    # place: token ``split_token``, the first token of character ``split_char``.
    split_token: int
    split_char: int
    probe: str  # the PROBE_CHARS characters of ``text`` before ``split_char``
    # Where a prompt that diverges from ``text`` can be re-tokenized from: the
    # first token of the character holding every ``checkpoint_tokens``-th token
    # (0, C, 2C, ...), and the start character of that token.
    checkpoint_token_indices: array  # int32
    checkpoint_chars: array  # int32


class _Match(NamedTuple):
    eid: int
    entry: _Entry
    split_token: int
    split_char: int
    extends: bool  # the prompt keeps ``entry.text[: entry.split_char]``
    # For a diverging prompt, the token and character of the checkpoint after
    # the split: the re-tokenized tail must match the cached ids up to there.
    next_checkpoint: tuple[int, int] | None = None


class PrefixTokenCache:
    """Splice a cached prefix's token ids with a freshly tokenized tail.

    Thread-safe. Eviction is least-recently-used, bounded by both entry count
    and total cached characters. A prompt that extends a cached entry replaces
    that entry rather than sitting alongside it, so a conversation costs one
    entry however many turns it has. A prompt that diverges from a cached entry
    is added next to it, since the divergence may be a branch of a history that
    continues.

    An unexpected error disables the cache, with a warning, and every prompt is
    tokenized in full from then on: a cache bug must never fail a request. A
    prompt the tokenizer itself rejects fails as it would without the cache and
    leaves the cache enabled.
    """

    def __init__(
        self, config: PrefixTokenCacheConfig, parallel_backend: object | None = None
    ) -> None:
        self._config = config
        # Backend tokenizer that encodes a long tail in exact pieces (see
        # ``_tokenize_tail``); only for a tokenizer that passed
        # ``_parallel_tail_gate``.
        self._parallel_backend = parallel_backend
        self._inflight_lock = threading.Lock()
        self._inflight = 0  # texts inside _tokenize_tail's encode_batch
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, _Entry] = OrderedDict()  # LRU order
        self._buckets: dict[int, dict[int, _Entry]] = {}
        self._total_chars = 0
        self._next_id = 0
        # Read and written without the lock: a bool flip is atomic, and the
        # worst case of a race is two threads each logging the disable warning.
        self.disabled = False
        # Counters, reported by periodic log lines and read by tests.
        self.hits = 0
        self.misses = 0
        self.resync_failures = 0
        # Hits on a cached prompt the new one diverges from (also in ``hits``).
        self.divergent_hits = 0
        # Cache-eligible prompts, routed or not; paces the periodic log line.
        self.requests = 0
        # Prompts another process tokenized through the route.
        self.routed = 0
        # Prompts tokenized here because the route failed.
        self.route_failures = 0
        # Tails (or missed prompts) encoded in parallel pieces, and those whose
        # pieces did not span their text and were encoded in one call instead.
        self.parallel_tails = 0
        self.parallel_fallbacks = 0
        self._route: Callable[[str, str], list[int] | None] | None = None

    def set_route(self, route: Callable[[str, str], list[int] | None] | None) -> None:
        """Hand prompts tagged with a routing key to ``route``, or stop if None.

        ``route(key, text)`` returns the ids of ``text`` as tokenized by the
        process that caches conversation ``key``, or None to tokenize it here,
        and raises :class:`RouteFailed` if that process did not answer; the
        prompt is then tokenized here too.
        """
        self._route = route

    def encode(self, tokenizer: OffsetTokenizer, text: str) -> list[int]:
        """Return the token ids of ``text`` without special tokens.

        Raises whatever the tokenizer raises for a prompt it cannot tokenize.
        """
        if self.disabled or len(text) < self._config.min_chars:
            return self._tokenize(tokenizer, text)[0]
        try:
            ids = self._routed(text)
            if ids is None:
                ids = self._encode_or_disable(tokenizer, text)
            return ids
        finally:
            self._count_request()

    def _routed(self, text: str) -> list[int] | None:
        """Ids from the process that owns ``text``'s conversation, if any."""
        route, key = self._route, _ROUTING_KEY.get()
        if route is None or key is None:
            return None
        try:
            ids = route(key, text)
        except RouteFailed as e:
            logger.debug(f"Tokenizing a prompt locally: {e}")
            with self._lock:
                self.route_failures += 1
            return None
        if ids is not None:
            with self._lock:
                self.routed += 1
        return ids

    def _encode_or_disable(self, tokenizer: OffsetTokenizer, text: str) -> list[int]:
        try:
            return self._encode(tokenizer, text)
        except Exception as e:
            # Raises, leaving the cache enabled, if the tokenizer rejects the
            # prompt: that is the request's error, not the cache's.
            ids = self._tokenize(tokenizer, text)[0]
            self.disabled = True
            logger.warning(
                f"Disabling the prefix token cache after an error: {e!r} ({self.summary()})"
            )
            return ids

    def _count_request(self) -> None:
        with self._lock:
            self.requests += 1
            report = self.requests % LOG_EVERY_REQUESTS == 0
            summary = self.summary() if report else None
        if summary is not None:
            logger.info(f"Prefix token cache: {summary}")

    def summary(self) -> str:
        """One-line hit-rate and occupancy summary. Caller need not hold the lock."""
        total = self.hits + self.misses
        rate = self.hits / total if total else 0.0
        text = (
            f"{self.hits}/{total} hits ({rate:.1%}, {self.divergent_hits} divergent), "
            f"{self.resync_failures} resync fallbacks, {self.routed} routed, "
            f"{self.route_failures} route failures, "
            f"{len(self._entries)} entries, {self._total_chars} cached chars"
        )
        if self._parallel_backend is not None:
            text += (
                f", {self.parallel_tails} parallel tails "
                f"({self.parallel_fallbacks} single-call fallbacks)"
            )
        return text

    def _encode(self, tokenizer: OffsetTokenizer, text: str) -> list[int]:
        found = self._lookup(text)
        ids = None
        if found is not None:
            entry = found.entry
            tail_ids, tail_offsets = self._tokenize_tail(tokenizer, text[found.split_char :])
            if self._resynced(entry, found.split_token, tail_ids) and self._aligned(
                found, tail_ids, tail_offsets
            ):
                ids = entry.ids[: found.split_token].tolist() + list(tail_ids)
                base_token, base_char = found.split_token, found.split_char
        if ids is None:
            tail_ids, tail_offsets = self._tokenize_tail(tokenizer, text)
            ids, base_token, base_char = tail_ids, 0, 0

        # Where a prompt extending this one will be re-tokenized from.
        split_token = len(ids) - self._config.overlap
        tail_index = split_token - base_token
        if tail_index >= 0:
            tail_index = _first_of_char(tail_offsets, tail_index)
            split_token = base_token + tail_index

        with self._lock:
            if found is None:
                self.misses += 1
            elif base_token == 0:
                self.misses += 1
                self.resync_failures += 1
            else:
                self.hits += 1
                self.divergent_hits += not found.extends
            # A prompt that reuses an entry supersedes it. A diverging prompt
            # may be a branch (a subagent off a shared history), so the entry
            # it was spliced from stays for the other branch.
            if found is not None and found.extends:
                self._remove(found.eid)
            if split_token > 0 and tail_index >= 0:
                checkpoint_token_indices, checkpoint_chars = self._checkpoints(
                    found, base_token, base_char, tail_offsets, len(ids)
                )
                self._insert(
                    text,
                    ids,
                    split_token,
                    base_char + tail_offsets[tail_index][0],
                    checkpoint_token_indices,
                    checkpoint_chars,
                )
        return ids

    @staticmethod
    def _tokenize(
        tokenizer: OffsetTokenizer, text: str
    ) -> tuple[list[int], Sequence[tuple[int, int]]]:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"]

    def _tokenize_tail(
        self, tokenizer: OffsetTokenizer, text: str
    ) -> tuple[list[int], Sequence[tuple[int, int]]]:
        """``_tokenize``, through one GIL-releasing ``encode_batch`` over exact pieces when on.

        The pieces' ids concatenate to the single call's ids, and their offsets,
        shifted by each piece's start, are the single call's offsets.
        """
        backend = self._parallel_backend
        if (
            backend is None
            or len(text) < 2 * PARALLEL_PIECE_CHARS
            or getattr(tokenizer, "backend_tokenizer", None) is not backend
            or not _backend_state_is_plain(tokenizer, backend)
        ):
            return self._tokenize(tokenizer, text)
        with self._inflight_lock:
            self._inflight += 1
            inflight = self._inflight
        try:
            got = _encode_pieces(backend, text, max(1, PARALLEL_MAX_PIECES // inflight))
        finally:
            with self._inflight_lock:
                self._inflight -= 1
        with self._lock:
            if got is None:
                self.parallel_fallbacks += 1
            else:
                self.parallel_tails += 1
        return self._tokenize(tokenizer, text) if got is None else got

    def _checkpoints(
        self,
        found: _Match | None,
        base_token: int,
        base_char: int,
        tail_offsets: Sequence[tuple[int, int]],
        num_ids: int,
    ) -> tuple[array, array]:
        """Checkpoint tokens and chars of ``base_token`` cached ids plus a tail."""
        step = self._config.checkpoint_tokens
        # Spliced ids before base_token are the cached entry's, at the same chars.
        num_kept = -(-base_token // step) if base_token else 0
        tokens = array("i", found.entry.checkpoint_token_indices[:num_kept] if num_kept else ())
        chars = array("i", found.entry.checkpoint_chars[:num_kept] if num_kept else ())
        for index in range(num_kept * step, num_ids, step):
            tail_index = _first_of_char(tail_offsets, index - base_token)
            tokens.append(base_token + tail_index)
            chars.append(base_char + tail_offsets[tail_index][0])
        return tokens, chars

    def _resynced(self, entry: _Entry, split_token: int, tail_ids: Sequence[int]) -> bool:
        """Whether the tokenizer re-synchronized with the cached ids at the seam."""
        cached_tail = entry.ids[split_token:]
        span = min(self._config.resync, len(tail_ids), len(cached_tail))
        return span > 0 and list(tail_ids[:span]) == cached_tail[:span].tolist()

    @staticmethod
    def _aligned(
        found: _Match, tail_ids: Sequence[int], tail_offsets: Sequence[tuple[int, int]]
    ) -> bool:
        """Whether a diverging prompt's tail matches the cached ids up to the next checkpoint.

        The resync span can lie inside a run of equal tokens, such as a long
        run of spaces, where a tail shifted by a character still agrees with
        the cached ids; the shift shows where the run ends, or as tokens that
        start one character off. The next checkpoint starts inside the common
        prefix, so an unshifted tail has the cached ids up to it and starts a
        token there.
        """
        if found.next_checkpoint is None:
            return True
        token, char = found.next_checkpoint
        index = token - found.split_token
        return (
            index < len(tail_ids)
            and tail_offsets[index][0] == char - found.split_char
            and list(tail_ids[:index]) == found.entry.ids[found.split_token : token].tolist()
        )

    def _bucket_key(self, text: str) -> int:
        return hash(text[: self._config.min_chars])

    def _lookup(self, text: str) -> _Match | None:
        """Best cached entry to splice ``text`` from, promoted to MRU if ``text`` extends it.

        The entry with the longest re-tokenization prefix that ``text`` keeps
        wins. Without one, or when it leaves more than two checkpoint intervals
        to re-tokenize, the ``DIVERGENT_CANDIDATES`` most recently added
        entries of the bucket are also tried, each split at the checkpoint one
        interval before its last checkpoint inside the common prefix, and the
        latest split wins.
        """
        with self._lock:
            candidates = list(self._buckets.get(self._bucket_key(text), {}).items())
        # Entries are immutable, so the comparisons run outside the lock. The
        # probe check rejects other conversations in O(PROBE_CHARS); only a true
        # prefix pays the full compare over the shared preamble.
        best: _Match | None = None
        for eid, entry in candidates:
            n = entry.split_char
            if (
                n <= len(text)
                and (best is None or n > best.split_char)
                and text[n - len(entry.probe) : n] == entry.probe
                and text.startswith(entry.text[:n])
            ):
                best = _Match(eid, entry, entry.split_token, entry.split_char, True)
        if best is None or self._leaves_long_tail(best, text):
            for eid, entry in candidates[-DIVERGENT_CANDIDATES:]:
                match = self._divergent_match(eid, entry, text)
                if match is not None and (best is None or match.split_token > best.split_token):
                    best = match
        # A diverging prompt is not promoted: when the history was rewritten
        # rather than branched, the entry it diverged from is dead.
        if best is not None and best.extends:
            with self._lock:
                if best.eid in self._entries:
                    self._entries.move_to_end(best.eid)
            # If it was evicted meanwhile the entry is still a valid prefix to
            # splice from; _remove() on it is a no-op.
        return best

    def _leaves_long_tail(self, match: _Match, text: str) -> bool:
        """Whether ``text`` extends ``match`` by more than two checkpoint intervals."""
        entry = match.entry
        chars_per_token = entry.split_char / max(entry.split_token, 1)
        tail_tokens = (len(text) - match.split_char) / max(chars_per_token, 1e-6)
        return tail_tokens > 2 * self._config.checkpoint_tokens

    def _divergent_match(self, eid: int, entry: _Entry, text: str) -> _Match | None:
        common = _common_prefix_len(entry.text, text)
        # The checkpoint after the split must start inside the common prefix.
        index = bisect.bisect_left(entry.checkpoint_chars, common) - 2
        if index < 1:
            return None
        return _Match(
            eid,
            entry,
            entry.checkpoint_token_indices[index],
            entry.checkpoint_chars[index],
            False,
            (entry.checkpoint_token_indices[index + 1], entry.checkpoint_chars[index + 1]),
        )

    def _insert(
        self,
        text: str,
        ids: Sequence[int],
        split_token: int,
        split_char: int,
        checkpoint_token_indices: array,
        checkpoint_chars: array,
    ) -> None:
        """Caller holds the lock."""
        key = self._bucket_key(text)
        bucket = self._buckets.setdefault(key, {})
        if any(entry.text == text for entry in bucket.values()):
            return  # concurrent misses on the same prompt
        eid, self._next_id = self._next_id, self._next_id + 1
        probe = text[max(split_char - PROBE_CHARS, 0) : split_char]
        entry = _Entry(
            text,
            array("i", ids),
            split_token,
            split_char,
            probe,
            checkpoint_token_indices,
            checkpoint_chars,
        )
        self._entries[eid] = entry
        bucket[eid] = entry
        self._total_chars += len(text)
        while self._entries and (
            len(self._entries) > self._config.max_entries
            or self._total_chars > self._config.max_total_chars
        ):
            self._remove(next(iter(self._entries)))

    def _remove(self, eid: int) -> None:
        """Caller holds the lock. A no-op if another thread already removed it."""
        entry = self._entries.pop(eid, None)
        if entry is None:
            return
        self._total_chars -= len(entry.text)
        key = self._bucket_key(entry.text)
        bucket = self._buckets[key]
        bucket.pop(eid, None)
        if not bucket:
            del self._buckets[key]


def _common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix, compared in blocks."""
    n, i, block = min(len(a), len(b)), 0, _COMPARE_BLOCK_CHARS
    while i < n and a[i : i + block] == b[i : i + block]:
        i += block
    # The first mismatch, if any, lies in the block at i; halve it to find it.
    lo, hi = min(i, n), min(i + block, n)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _first_of_char(offsets: Sequence[tuple[int, int]], index: int) -> int:
    """First token of the character token ``index`` starts in.

    A character tokenized into several tokens (a byte-fallback character, an
    expanded ligature) reports the same start for each; a split must not
    separate them, or the tail would repeat the tokens of that character.
    """
    while index > 0 and offsets[index - 1][0] == offsets[index][0]:
        index -= 1
    return index


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x2E80 <= o <= 0x9FFF
        or 0xF900 <= o <= 0xFAFF
        or 0xFE30 <= o <= 0xFE4F
        or 0xFF00 <= o <= 0xFFEF
        or o >= 0x20000
    )


def _is_exact_cut(text: str, cut: int) -> bool:
    """Whether ``ids(text) == ids(text[:cut]) + ids(text[cut:])`` for a gated tokenizer."""
    if cut <= 0 or cut >= len(text) or text[cut] != " ":
        return False
    prev = text[cut - 1]
    return not (
        prev.isspace()
        or prev in "\u200b\u2060\ufeff"
        or unicodedata.category(prev)[0] == "N"
        or _is_cjk(prev)
    )


def _piece_cuts(text: str, n_pieces: int) -> list[int]:
    """Exact cuts splitting ``text`` into at most ``n_pieces`` pieces of >= PARALLEL_PIECE_CHARS.

    Each cut is the first ``_is_exact_cut`` point at or after the nominal cut,
    looking PARALLEL_CUT_SEARCH chars ahead; if a window has none, the piece
    grows into the next window. The last piece is also >= PARALLEL_PIECE_CHARS.
    """
    n = len(text)
    if n_pieces <= 1 or n < 2 * PARALLEL_PIECE_CHARS:
        return []
    size = max(PARALLEL_PIECE_CHARS, -(-n // n_pieces))
    last = n - PARALLEL_PIECE_CHARS  # a cut may lie at most here
    cuts: list[int] = []
    lo = size
    while len(cuts) < n_pieces - 1 and lo <= last:
        hi = min(lo + PARALLEL_CUT_SEARCH, last)
        c = text.find(" ", lo, hi + 1)
        while c != -1 and not _is_exact_cut(text, c):
            c = text.find(" ", c + 1, hi + 1)
        if c == -1:
            lo = hi + 1
            continue
        cuts.append(c)
        lo = c + size
    return cuts


class _PieceOffsets:
    """Offsets of concatenated piece encodings, read lazily through ``token_to_chars``.

    Indexing (int or slice) returns the same ``(start, end)`` tuples, in chars
    of the whole text, as the single call's ``offset_mapping``.
    """

    __slots__ = ("_encs", "_char_starts", "_tok_starts", "_n")

    def __init__(self, encs: Sequence, char_starts: Sequence[int], lengths: Sequence[int]):
        self._encs = encs
        self._char_starts = char_starts
        tok_starts = []
        n = 0
        for length in lengths:
            tok_starts.append(n)
            n += length
        self._tok_starts = tok_starts
        self._n = n

    def __len__(self) -> int:
        return self._n

    def _at(self, i: int) -> tuple[int, int]:
        p = bisect.bisect_right(self._tok_starts, i) - 1
        start, end = self._encs[p].token_to_chars(i - self._tok_starts[p])
        base = self._char_starts[p]
        return (base + start, base + end)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._at(j) for j in range(*i.indices(self._n))]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError("offset index out of range")
        return self._at(i)


def _encode_pieces(
    backend: object, text: str, n_pieces: int
) -> tuple[list[int], _PieceOffsets] | None:
    """Ids and lazy offsets of ``text`` from one ``encode_batch`` over exact pieces.

    None when a piece's encoding does not span exactly its piece (the caller
    then makes the single call).
    """
    cuts = _piece_cuts(text, n_pieces)
    starts = [0, *cuts]
    ends = [*cuts, len(text)]
    pieces = [text[a:b] for a, b in zip(starts, ends)]
    encs = backend.encode_batch(pieces, add_special_tokens=False)
    ids: list[int] = []
    lengths = []
    for enc, piece in zip(encs, pieces):
        n = len(enc)
        first = enc.token_to_chars(0) if n else None
        end = enc.token_to_chars(n - 1) if n else None
        if first is None or end is None or first[0] != 0 or end[1] != len(piece):
            return None
        ids.extend(enc.ids)
        lengths.append(n)
    return ids, _PieceOffsets(encs, starts, lengths)


def _backend_state_is_plain(tokenizer: object, backend: object) -> bool:
    """Whether ``encode_batch`` sees the state the tokenizer call would reset it to.

    ``encode_batch`` skips the HF call's truncation/padding/special-token reset.
    """
    return (
        backend.truncation is None
        and backend.padding is None
        and not getattr(backend, "encode_special_tokens", False)
        and not getattr(tokenizer, "split_special_tokens", False)
    )


def _space_cut_gate(tokenizer: object) -> tuple[bool, str]:
    """Whether a U+0020 cut (see ``_is_exact_cut``) is exact for ``tokenizer``, and why.

    Requires, from the backend's serialized form: no normalizer (or an empty
    Sequence, or NFC, which never composes across U+0020); a pre-tokenizer
    ``Sequence[Split(Isolated) for a pattern set in _CUT_SAFE_SPLIT_SEQUENCES,
    ByteLevel(add_prefix_space=False, use_regex=False)]``; a BPE model without
    dropout; a post-processor that keeps untrimmed offsets; and added tokens
    with no whitespace and no strip or single-word flags. Then checks a probe
    text empirically. Anything else keeps the cut off.
    """
    try:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            return False, "no backend tokenizer"
        spec = json.loads(backend.to_str())
        norm = spec.get("normalizer")
        if norm is not None and not (
            norm.get("type") == "NFC"
            or (norm.get("type") == "Sequence" and not norm.get("normalizers"))
        ):
            return False, f"normalizer {norm.get('type')}"
        pre = spec.get("pre_tokenizer") or {}
        steps = pre.get("pretokenizers") or []
        if pre.get("type") != "Sequence" or len(steps) < 2:
            return False, f"pre_tokenizer {pre.get('type')}"
        *splits, last = steps
        if not (
            last.get("type") == "ByteLevel"
            and last.get("add_prefix_space") is False
            and last.get("use_regex") is False
        ):
            return False, "pre_tokenizer does not end in ByteLevel without regex/prefix space"
        patterns = []
        for split in splits:
            if (
                split.get("type") != "Split"
                or split.get("behavior") != "Isolated"
                or split.get("invert")
                or "Regex" not in (split.get("pattern") or {})
            ):
                return False, f"pre_tokenizer step {split.get('type')}"
            patterns.append(split["pattern"]["Regex"])
        if tuple(patterns) not in _CUT_SAFE_SPLIT_SEQUENCES:
            return False, "split patterns not known to be cut-safe"
        model = spec.get("model") or {}
        if model.get("type") != "BPE" or model.get("dropout"):
            return False, f"model {model.get('type')} dropout {model.get('dropout')}"
        post = spec.get("post_processor")
        if post is not None:
            kind = post.get("type")
            if kind == "ByteLevel":
                if post.get("trim_offsets"):
                    return False, "post_processor trims offsets"
            elif kind != "TemplateProcessing":
                return False, f"post_processor {kind}"
        for added in spec.get("added_tokens") or []:
            content = added.get("content", "")
            if any(c.isspace() for c in content) or (
                added.get("lstrip") or added.get("rstrip") or added.get("single_word")
            ):
                return False, f"added token {content!r} may straddle a cut"
        # Empirical probe: contiguous offsets, and the split identity at every
        # qualifying cut.
        probe = _GATE_PROBE
        enc = tokenizer(probe, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
        ascii_offsets = [o for o in offsets if o[1] <= 33]  # probe[:33] is ASCII
        if not ascii_offsets or ascii_offsets[0][0] != 0:
            return False, "probe offsets do not start at 0"
        for a, b in zip(ascii_offsets, ascii_offsets[1:]):
            if a[1] != b[0]:
                return False, "probe offsets are not contiguous"
        starts = {o[0] for o in offsets}
        for cut in range(1, len(probe)):
            if not _is_exact_cut(probe, cut):
                continue
            left = tokenizer(probe[:cut], add_special_tokens=False)["input_ids"]
            right = tokenizer(probe[cut:], add_special_tokens=False)["input_ids"]
            if list(left) + list(right) != ids:
                return False, f"probe split at {cut} is not exact"
            if cut not in starts:
                return False, f"probe cut {cut} is not a token start"
        return True, "byte-level BPE with cut-safe split patterns"
    except Exception as e:  # noqa: BLE001 - any doubt keeps the cut off
        return False, f"gate error {e!r}"


def _parallel_tail_gate(tokenizer: object) -> tuple[object | None, str]:
    """The backend to encode pieces with, or None, and why.

    Requires ``_space_cut_gate`` (so the cut rule is exact), the backend's
    ``encode_batch``, and an empirical probe against the single call, ids and
    every offset.
    """
    exact, why = _space_cut_gate(tokenizer)
    if not exact:
        return None, why
    try:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None or not hasattr(backend, "encode_batch"):
            return None, "no backend encode_batch"
        if not _backend_state_is_plain(tokenizer, backend):
            return None, "backend truncation/padding/special-token state set"
        unit = _GATE_PROBE + ". "
        probe = unit * (6 * PARALLEL_PIECE_CHARS // len(unit) + 1)
        enc = tokenizer(probe, add_special_tokens=False, return_offsets_mapping=True)
        ref_ids, ref_offsets = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
        got = _encode_pieces(backend, probe, 4)
        if got is None:
            return None, "probe pieces do not span their text"
        ids, offsets = got
        if ids != ref_ids:
            return None, "probe piece ids differ from the single call"
        if list(offsets[0:]) != ref_offsets:
            return None, "probe piece offsets differ from the single call"
        return backend, "encode_batch over exact pieces matches the single call"
    except Exception as e:  # noqa: BLE001 - any doubt keeps the single call
        return None, f"probe failed ({e!r})"


def _splices_wrongly(tokenizer: OffsetTokenizer, config: PrefixTokenCacheConfig) -> bool:
    """Whether a tail the cache would accept at the seam can differ from full tokenization.

    Tokenizers that alter every text they are called on, such as one whose
    normalizer prepends ``▁``, shift a tail by a character. Inside a run of
    equal tokens the shift passes the resync check and only shows at the end
    of the run, so the probe splits inside a long run of spaces.
    """
    text = "x" + " " * 4096 + "y"
    ids, offsets = PrefixTokenCache._tokenize(tokenizer, text)
    split = next((i for i, (start, _) in enumerate(offsets) if start >= 1024), None)
    if split is None:
        return False
    split = _first_of_char(offsets, split)
    tail_ids = PrefixTokenCache._tokenize(tokenizer, text[offsets[split][0] :])[0]
    span = min(config.resync, len(tail_ids), len(ids) - split)
    resynced = list(tail_ids[:span]) == list(ids[split : split + span])
    return resynced and list(ids[:split]) + list(tail_ids) != list(ids)


def create_prefix_token_cache(tokenizer: object) -> PrefixTokenCache | None:
    """Return a cache for ``tokenizer`` if the tokenizer can support one.

    Returns None when there is no tokenizer, it cannot report offsets, or a
    spliced tail can differ from tokenizing the whole prompt.
    Raises ``ValueError`` for a malformed env override.
    """
    if tokenizer is None:
        return None
    if not getattr(tokenizer, "is_fast", False):
        logger.warning(
            "enable_tokenization_cache is set but the tokenizer is not a fast "
            "tokenizer, which the prefix token cache needs for offset mappings; "
            "disabling it."
        )
        return None
    config = PrefixTokenCacheConfig.from_env()
    try:
        unsafe = _splices_wrongly(tokenizer, config)
    except Exception as e:
        logger.warning(
            f"Could not probe the tokenizer for the prefix token cache ({e!r}); disabling it."
        )
        return None
    if unsafe:
        logger.warning(
            "enable_tokenization_cache is set but the tokenizer changes the start "
            "of every text it tokenizes (for example, its normalizer prepends a "
            "space marker), so spliced token ids could differ from tokenizing "
            "the whole prompt; disabling the prefix token cache."
        )
        return None
    parallel_backend, why = _parallel_tail_gate(tokenizer)
    logger.info(
        f"Prefix token cache enabled: {config}; parallel tail tokenization "
        f"{'on' if parallel_backend is not None else 'off'} ({why})"
    )
    return PrefixTokenCache(config, parallel_backend=parallel_backend)
