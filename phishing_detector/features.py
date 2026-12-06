"""Lexical URL feature extraction; no network lookups are performed."""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from collections.abc import Iterable
from urllib.parse import urlsplit

import pandas as pd

FEATURE_COLUMNS = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "fragment_length",
    "hostname_dot_count",
    "subdomain_count",
    "digit_count",
    "digit_ratio",
    "letter_count",
    "letter_ratio",
    "hyphen_count",
    "at_sign_count",
    "question_mark_count",
    "ampersand_count",
    "equals_count",
    "encoded_character_count",
    "underscore_count",
    "slash_count",
    "special_character_count",
    "path_segment_count",
    "tld_length",
    "has_https",
    "has_ip_hostname",
    "has_userinfo",
    "has_explicit_port",
    "has_punycode",
    "has_suspicious_keyword",
    "hostname_entropy",
)

_ENCODED_CHARACTER = re.compile(r"%[0-9a-fA-F]{2}")
_SUSPICIOUS_KEYWORD = re.compile(
    r"(?<![a-z0-9])(?:account|bank|confirm|login|password|secure|"
    r"signin|update|verify)(?![a-z0-9])"
)


def _is_ip_address(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return True


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def extract_url_features(url: str) -> dict[str, int | float]:
    """Extract stable numeric features from one URL without resolving it."""
    if not isinstance(url, str):
        raise TypeError("URL must be a string.")

    value = url.strip()
    if not value:
        raise ValueError("URL must not be empty.")

    parse_value = value if "://" in value else f"//{value}"
    try:
        parsed = urlsplit(parse_value)
        hostname = (parsed.hostname or "").lower()
        explicit_port = parsed.port is not None
    except ValueError as error:
        raise ValueError("URL has invalid syntax or port.") from error
    if not hostname:
        raise ValueError("URL must include a hostname.")

    letters = sum(character.isalpha() for character in value)
    digits = sum(character.isdigit() for character in value)
    hostname_parts = hostname.split(".")
    path_segments = [segment for segment in parsed.path.split("/") if segment]
    top_level_domain = hostname_parts[-1] if len(hostname_parts) > 1 else ""
    searchable_text = f"{hostname} {parsed.path} {parsed.query}".lower()

    return {
        "url_length": len(value),
        "hostname_length": len(hostname),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "fragment_length": len(parsed.fragment),
        "hostname_dot_count": hostname.count("."),
        "subdomain_count": max(len(hostname_parts) - 2, 0),
        "digit_count": digits,
        "digit_ratio": digits / len(value),
        "letter_count": letters,
        "letter_ratio": letters / len(value),
        "hyphen_count": value.count("-"),
        "at_sign_count": value.count("@"),
        "question_mark_count": value.count("?"),
        "ampersand_count": value.count("&"),
        "equals_count": value.count("="),
        "encoded_character_count": len(_ENCODED_CHARACTER.findall(value)),
        "underscore_count": value.count("_"),
        "slash_count": value.count("/"),
        "special_character_count": sum(
            not character.isalnum() for character in value
        ),
        "path_segment_count": len(path_segments),
        "tld_length": len(top_level_domain),
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_ip_hostname": int(_is_ip_address(hostname)),
        "has_userinfo": int(parsed.username is not None or parsed.password is not None),
        "has_explicit_port": int(explicit_port),
        "has_punycode": int("xn--" in hostname),
        "has_suspicious_keyword": int(bool(_SUSPICIOUS_KEYWORD.search(searchable_text))),
        "hostname_entropy": _entropy(hostname),
    }


def extract_feature_frame(urls: Iterable[str] | pd.Series) -> pd.DataFrame:
    """Return one numeric feature row per URL, preserving Series indices."""
    if isinstance(urls, pd.Series):
        values = urls.tolist()
        index = urls.index
    else:
        values = list(urls)
        index = None

    rows = [extract_url_features(url) for url in values]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS, index=index)
