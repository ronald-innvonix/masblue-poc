"""Validate bearer JWTs issued by the existing application."""

import base64
import hashlib
import json
from typing import Any
from uuid import UUID

import jwt
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from app.core.config import Settings
from app.core.exceptions import ServiceConfigurationError, UnauthorizedError
from app.schemas.common import CurrentUser


def _decode_database_user_id(subject: str, aes_secret_key: str | None) -> str | None:
    """Resolve a UUID subject directly or decrypt the issuer's CryptoJS AES value."""
    try:
        return str(UUID(subject))
    except ValueError:
        pass
    if not aes_secret_key:
        return None

    try:
        encrypted = base64.b64decode(subject, validate=True)
        if len(encrypted) < 32 or encrypted[:8] != b"Salted__":
            return None
        salt = encrypted[8:16]
        password = aes_secret_key.encode("utf-8")
        material = b""
        previous = b""
        while len(material) < 48:
            previous = hashlib.md5(
                previous + password + salt,
                usedforsecurity=False,
            ).digest()
            material += previous
        decryptor = Cipher(
            algorithms.AES(material[:32]),
            modes.CBC(material[32:48]),
        ).decryptor()
        padded = decryptor.update(encrypted[16:]) + decryptor.finalize()
        unpadder = padding.PKCS7(algorithms.AES.block_size).unpadder()
        plaintext = unpadder.update(padded) + unpadder.finalize()
        decoded = json.loads(plaintext.decode("utf-8"))
        return str(UUID(decoded)) if isinstance(decoded, str) else None
    except (ValueError, UnicodeDecodeError):
        return None


def decode_access_token(token: str, settings: Settings) -> CurrentUser:
    """Validate a Node-issued token and expose its subject and claims."""
    algorithm = settings.jwt_algorithm
    # Select key type from the configured algorithm to avoid accepting token-chosen algorithms.
    key = settings.jwt_secret if algorithm.startswith("HS") else settings.jwt_public_key
    if not key:
        raise ServiceConfigurationError
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            key,
            algorithms=[algorithm],
            options={"require": ["sub"]},
        )
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError from exc
    subject = claims.get("sub")
    if not isinstance(subject, str | int) or not str(subject):
        raise UnauthorizedError
    subject_value = str(subject)
    return CurrentUser(
        user_id=subject_value,
        claims=claims,
        database_user_id=_decode_database_user_id(subject_value, settings.aes_secret_key),
    )
