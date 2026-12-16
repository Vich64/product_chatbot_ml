"""Authentication and authorization primitives (scrypt hashing, HS256 JWT, FastAPI deps)."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
from typing import Any, Literal
import uuid

from fastapi import Header, HTTPException

from catalogsearch import config
from catalogsearch.monitoring.user_store import get_user_store

logger = logging.getLogger(__name__)

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 32 * 1024 * 1024

_EMAIL_RE = re.compile(
    r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+$"
)

_EPHEMERAL_SECRET_LOCK = threading.Lock()
_EPHEMERAL_JWT_SECRET: str | None = None


class AuthTokenError(ValueError):
    """Raised when a JWT token is malformed, invalid, wrong-type, or expired."""


# ---------------------------------------------------------------------------
# Email Validation & Password Hashing (RFC 7914 scrypt)
# ---------------------------------------------------------------------------
def normalize_and_validate_email(email: str) -> str:
    """Normalize email to lowercase and validate syntax."""
    cleaned = str(email or "").strip().lower()
    if not cleaned or len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please provide a valid email address.")
    return cleaned


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padded = segment + "=" * ((4 - len(segment) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception as exc:
        raise AuthTokenError("Malformed base64url segment.") from exc


def hash_password(password: str) -> str:
    """Hash a password using memory-hard scrypt (stdlib RFC 7914)."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64url_encode(salt)}${_b64url_encode(derived)}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt (or argon2) hash in constant time."""
    if not password or not stored_hash:
        return False

    if stored_hash.startswith("scrypt$"):
        parts = stored_hash.split("$")
        if len(parts) != 6:
            return False
        try:
            n_val = int(parts[1])
            r_val = int(parts[2])
            p_val = int(parts[3])
            salt = _b64url_decode(parts[4])
            expected = _b64url_decode(parts[5])
            if n_val <= 1 or n_val > 2**18 or r_val <= 0 or p_val <= 0:
                return False
            derived = hashlib.scrypt(
                password.encode("utf-8"),
                salt=salt,
                n=n_val,
                r=r_val,
                p=p_val,
                maxmem=max(_SCRYPT_MAXMEM, 128 * n_val * r_val * 2),
                dklen=len(expected),
            )
            return hmac.compare_digest(derived, expected)
        except Exception:
            return False

    if stored_hash.startswith("$argon2"):
        try:
            from argon2 import PasswordHasher

            PasswordHasher().verify(stored_hash, password)
            return True
        except Exception:
            return False

    return False


# Used to equalize login latency when an account email does not exist
_DUMMY_PASSWORD_HASH: str = hash_password("catalogsearch-dummy-timing-guard")


def dummy_verify_password(password: str) -> None:
    """Run constant-cost password check to resist user-enumeration timing attacks."""
    verify_password(password, _DUMMY_PASSWORD_HASH)


# ---------------------------------------------------------------------------
# JWT HS256 (RFC 7519) & Token Hashing
# ---------------------------------------------------------------------------
def _get_jwt_secret() -> bytes:
    global _EPHEMERAL_JWT_SECRET
    configured = (config.JWT_SECRET_KEY or "").strip()
    if configured:
        return configured.encode("utf-8")

    with _EPHEMERAL_SECRET_LOCK:
        if _EPHEMERAL_JWT_SECRET is None:
            _EPHEMERAL_JWT_SECRET = secrets.token_urlsafe(48)
            logger.warning(
                "JWT_SECRET_KEY is not configured; using an ephemeral per-process secret. "
                "Set JWT_SECRET_KEY in .env or Render for persistent sessions across restarts."
            )
        return _EPHEMERAL_JWT_SECRET.encode("utf-8")


def _encode_jwt(payload: dict[str, Any]) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(_get_jwt_secret(), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_token(token: str, *, expected_type: Literal["access", "refresh"]) -> dict[str, Any]:
    """Decode and strictly verify an HS256 JWT token."""
    raw = str(token or "").strip()
    parts = raw.split(".")
    if len(parts) != 3:
        raise AuthTokenError("Malformed JWT token.")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
    except Exception as exc:
        raise AuthTokenError("Invalid JWT header.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise AuthTokenError("Unsupported JWT algorithm or header.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(_get_jwt_secret(), signing_input, hashlib.sha256).digest()
    provided_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(expected_sig, provided_sig):
        raise AuthTokenError("Invalid JWT signature.")

    try:
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise AuthTokenError("Invalid JWT payload.") from exc

    if not isinstance(claims, dict):
        raise AuthTokenError("Invalid JWT payload structure.")

    exp = claims.get("exp")
    if not isinstance(exp, (int, float)) or time.time() >= float(exp):
        raise AuthTokenError("Token has expired.")

    if claims.get("type") != expected_type:
        raise AuthTokenError(f"Expected '{expected_type}' token.")

    if not claims.get("sub"):
        raise AuthTokenError("Token is missing subject claim.")

    return claims


def hash_token(raw_token: str) -> str:
    """Hash a refresh token with SHA-256 before storing in the database."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_access_token(user: dict[str, Any]) -> tuple[str, int]:
    """Create a short-lived signed JWT access token and return `(token, expires_in_seconds)`."""
    now = int(time.time())
    expires_in = max(60, int(config.ACCESS_TOKEN_EXPIRE_MINUTES) * 60)
    payload = {
        "sub": str(user["id"]),
        "email": str(user["email"]),
        "role": str(user.get("role") or "user"),
        "type": "access",
        "jti": str(uuid.uuid4()),
        "iat": now,
        "exp": now + expires_in,
    }
    return _encode_jwt(payload), expires_in


def create_refresh_token(user: dict[str, Any]) -> tuple[str, str, datetime]:
    """Create a signed JWT refresh token and return `(token, token_id, expires_at_utc)`."""
    now_dt = datetime.now(timezone.utc)
    expires_at = now_dt + timedelta(days=max(1, int(config.REFRESH_TOKEN_EXPIRE_DAYS)))
    token_id = str(uuid.uuid4())
    payload = {
        "sub": str(user["id"]),
        "role": str(user.get("role") or "user"),
        "type": "refresh",
        "jti": token_id,
        "iat": int(now_dt.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    return _encode_jwt(payload), token_id, expires_at


def public_user_dict(user: dict[str, Any]) -> dict[str, Any]:
    """Strip sensitive fields (`password_hash`) before returning a user object."""
    return {
        "id": str(user["id"]),
        "email": str(user["email"]),
        "display_name": str(user.get("display_name") or ""),
        "role": str(user.get("role") or "user"),
        "created_at": str(user["created_at"]),
    }


# ---------------------------------------------------------------------------
# FastAPI Authentication & Authorization Dependencies
# ---------------------------------------------------------------------------
def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def _authenticate_access_token(token: str) -> dict[str, Any]:
    try:
        claims = decode_token(token, expected_type="access")
    except AuthTokenError as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from None

    user = get_user_store().get_user_by_id(str(claims["sub"]))
    if user is None or not user.get("is_active", True):
        raise HTTPException(
            status_code=401,
            detail="User account not found or inactive.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def get_current_user(
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict[str, Any]:
    """Require a valid Bearer access JWT and return the active user record."""
    token = _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Provide a valid Bearer access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _authenticate_access_token(token)


def get_optional_current_user(
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict[str, Any] | None:
    """Return the authenticated user if a Bearer token is sent, or None for guest requests."""
    if authorization is None or not authorization.strip():
        return None
    token = _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _authenticate_access_token(token)


def require_admin_access(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Authorize admin/monitoring endpoints via either `role == 'admin'` JWT or `ADMIN_API_KEY`.

    Backwards-compatible behavior:
    - If a valid `X-API-Key` matching `ADMIN_API_KEY` is provided -> allow.
    - If `Authorization: Bearer <token>` is provided:
      - Matches `ADMIN_API_KEY` -> allow.
      - Valid JWT access token with `role == 'admin'` -> allow (`403` for non-admin users, `401` if invalid/expired JWT).
      - Non-JWT Bearer string when `ADMIN_API_KEY` is set -> `403 Invalid API key.`
    - If no credentials provided:
      - `ADMIN_API_KEY` is configured -> `401 Authentication required.`
      - `ADMIN_API_KEY` is empty (local dev) -> allow.
    """
    expected_key = (config.ADMIN_API_KEY or "").strip()

    if x_api_key is not None and x_api_key.strip():
        if expected_key and secrets.compare_digest(x_api_key.strip(), expected_key):
            return
        raise HTTPException(status_code=403, detail="Invalid API key.")

    bearer_token = _extract_bearer_token(authorization)
    if bearer_token is not None:
        if expected_key and secrets.compare_digest(bearer_token, expected_key):
            return
        if bearer_token.count(".") == 2:
            user = _authenticate_access_token(bearer_token)
            if user.get("role") == "admin":
                return
            raise HTTPException(status_code=403, detail="Admin privileges required.")
        raise HTTPException(status_code=403, detail="Invalid API key.")

    if expected_key:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Supply a valid X-API-Key header or admin Bearer token.",
        )
