"""
Single source of truth for *provider name* normalization -- separate from
`column_aliases.py`, which normalizes *column headers*, not the values that
land in them. A `provider` column can legitimately contain "AWS", "Amazon
Web Services", or "AWS Skill Builder" across different exports and all
three mean the same real-world provider; this module is the one place that
decides what a provider VALUE means, so every ingestion path (raw_folder.py's
folder-name-based source_type fallback, loaders.py's per-row provider field)
resolves it identically instead of each maintaining its own partial list.

Onboarding a new official provider source only requires adding one entry to
PROVIDER_ALIASES below -- no other file needs a code change.
"""
from __future__ import annotations


def _norm(s: str) -> str:
    return s.strip().lower()


# canonical_name -> known aliases/spellings that should resolve to it.
# The canonical name itself always resolves to itself (see _ALIAS_LOOKUP
# construction below), so exact-canonical input is always a no-op.
PROVIDER_ALIASES: dict[str, list[str]] = {
    "Oracle University": ["oracle"],
    "AWS Skill Builder": ["aws", "amazon web services"],
    "IBM SkillsBuild": ["ibm"],
    "Cisco Networking Academy": ["cisco", "cisco netacad"],
    "Google Skills Boost": ["google skills", "google cloud skills boost"],
}

# Aggregator platforms are expected to already spell their own canonical
# name correctly in source data (no known messy alias variants to fold),
# but are listed here so the registry can answer "official, aggregator, or
# unknown" for any provider name, not just the official ones.
AGGREGATOR_PROVIDER_CANONICAL_NAMES: frozenset[str] = frozenset({"coursera", "udemy"})

OFFICIAL_PROVIDER_CANONICAL_NAMES: frozenset[str] = frozenset(_norm(name) for name in PROVIDER_ALIASES)


def _build_alias_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, aliases in PROVIDER_ALIASES.items():
        for name in (canonical, *aliases):
            lookup[_norm(name)] = canonical
    return lookup


_ALIAS_LOOKUP: dict[str, str] = _build_alias_lookup()


def normalize_provider_name(name: str | None) -> str | None:
    """Resolve any known spelling/alias of an onboarded official provider
    to its single canonical name (e.g. "AWS" / "Amazon Web Services" ->
    "AWS Skill Builder"). A name that doesn't match any known alias --
    including aggregator names like "Coursera"/"Udemy", and any provider
    not yet onboarded here -- passes through completely unchanged. This
    only ever narrows spelling variance for providers it explicitly
    knows about; it never invents or guesses a provider name."""
    if not name or not name.strip():
        return name
    return _ALIAS_LOOKUP.get(_norm(name), name)


def default_source_type_for_provider(provider: str | None) -> str | None:
    """Given a (ideally already-normalized) provider name, return the
    source_type it implies -- "official" or "aggregator" -- or None if
    the provider isn't in this registry, in which case the caller should
    fall back to another signal (e.g. the containing raw/ folder name,
    as raw_folder.py does)."""
    if not provider or not provider.strip():
        return None
    key = _norm(provider)
    if key in OFFICIAL_PROVIDER_CANONICAL_NAMES:
        return "official"
    if key in AGGREGATOR_PROVIDER_CANONICAL_NAMES:
        return "aggregator"
    return None
