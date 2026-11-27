"""Cryptographic primitives for API key generation, hashing, and constant-time verification."""

import hashlib
import hmac
import re
import secrets

API_KEY_REGEX = re.compile(r"^ed_(?P<env>[a-z0-9]+)_(?P<prefix>[a-z0-9]{8,16})_(?P<secret>[A-Za-z0-9_-]{32,64})$")


def hash_secret(secret: str) -> str:
    """Compute SHA-256 hex digest of the raw secret token."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def generate_api_key(
    env: str = "live",
    name: str = "Default Key",
) -> tuple[str, str, str]:
    """Generate a cryptographically secure, workspace-scoped API key.

    Format: `ed_{env}_{prefix}_{secret}`
    - `env`: deployment environment identifier (e.g., 'live', 'test', 'dev')
    - `prefix`: 8 hex chars (stored plaintext for O(1) indexed lookup)
    - `secret`: 32-byte URL-safe base64 string (only hashed version is stored)

    Returns:
        tuple[raw_key, key_prefix, hashed_secret]:
        - raw_key: plaintext token shown ONCE to the user upon creation.
        - key_prefix: full lookup prefix e.g. 'ed_live_a1b2c3d4' (<= 16 chars).
        - hashed_secret: SHA-256 hex digest for secure persistent storage.
    """
    clean_env = env.strip().lower()[:4]
    random_prefix = secrets.token_hex(4)  # 8 hex characters
    full_prefix = f"ed_{clean_env}_{random_prefix}"  # e.g., 'ed_live_a1b2c3d4' (16 chars)
    raw_secret = secrets.token_urlsafe(32)  # 43 url-safe base64 characters

    raw_key = f"{full_prefix}_{raw_secret}"
    hashed_secret = hash_secret(raw_secret)

    return raw_key, full_prefix, hashed_secret


def parse_raw_api_key(raw_key: str) -> tuple[str, str] | None:
    """Parse a raw API key token into (lookup_prefix, raw_secret).

    Returns None if the key format is invalid.
    """
    if not raw_key or not isinstance(raw_key, str):
        return None

    raw_key = raw_key.strip()
    match = API_KEY_REGEX.match(raw_key)
    if not match:
        return None

    env = match.group("env")
    prefix = match.group("prefix")
    secret = match.group("secret")
    lookup_prefix = f"ed_{env}_{prefix}"
    return lookup_prefix, secret


def verify_secret(raw_secret: str, stored_hashed_secret: str) -> bool:
    """Perform constant-time comparison between raw secret and stored SHA-256 digest."""
    computed_hash = hash_secret(raw_secret)
    return hmac.compare_digest(computed_hash, stored_hashed_secret)

