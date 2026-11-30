"""Phase 1 tests: authenticated encryption for persisted OAuth tokens."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.security.token_cipher import (
    FernetTokenCipher,
    TokenDecryptionError,
    TokenEncryptionNotConfiguredError,
    validate_key_id,
)

KEY = Fernet.generate_key().decode()


def _cipher(key_id: str = "v1") -> FernetTokenCipher:
    return FernetTokenCipher(SecretStr(KEY), key_id=key_id)


def test_round_trip_is_authenticated_ciphertext() -> None:
    cipher = _cipher()
    ciphertext = cipher.encrypt("refresh-token-value")
    assert ciphertext != "refresh-token-value"
    assert ciphertext.isascii()
    assert cipher.decrypt(ciphertext) == "refresh-token-value"


def test_encryption_is_randomized() -> None:
    cipher = _cipher()
    assert cipher.encrypt("same") != cipher.encrypt("same")


def test_wrong_key_cannot_decrypt() -> None:
    ciphertext = _cipher().encrypt("secret")
    other = FernetTokenCipher(SecretStr(Fernet.generate_key().decode()))
    with pytest.raises(TokenDecryptionError):
        other.decrypt(ciphertext)


def test_tampered_ciphertext_is_rejected() -> None:
    cipher = _cipher()
    ciphertext = cipher.encrypt("secret")
    tampered = ("A" if ciphertext[0] != "A" else "B") + ciphertext[1:]
    with pytest.raises(TokenDecryptionError):
        cipher.decrypt(tampered)


@pytest.mark.parametrize("value", ["", "   ", "not-a-fernet-key", "x" * 40])
def test_invalid_key_material_fails_closed(value: str) -> None:
    with pytest.raises(TokenEncryptionNotConfiguredError):
        FernetTokenCipher(SecretStr(value))


def test_missing_key_fails_closed() -> None:
    with pytest.raises(TokenEncryptionNotConfiguredError):
        FernetTokenCipher(None)  # type: ignore[arg-type]


def test_from_settings_requires_a_key() -> None:
    settings = SimpleNamespace(
        oauth_token_encryption_key=None,
        oauth_token_encryption_key_id="v1",
    )
    with pytest.raises(TokenEncryptionNotConfiguredError):
        FernetTokenCipher.from_settings(settings)  # type: ignore[arg-type]


def test_from_settings_uses_configured_key_and_id() -> None:
    settings = SimpleNamespace(
        oauth_token_encryption_key=SecretStr(KEY),
        oauth_token_encryption_key_id="v7",
    )
    cipher = FernetTokenCipher.from_settings(settings)  # type: ignore[arg-type]
    assert cipher.key_id == "v7"
    assert cipher.decrypt(cipher.encrypt("token")) == "token"


@pytest.mark.parametrize("value", ["", "   ", "x" * 33, "bad\nlabel"])
def test_key_ids_are_validated(value: str) -> None:
    with pytest.raises(TokenEncryptionNotConfiguredError):
        validate_key_id(value)


def test_key_id_is_trimmed_and_bounded() -> None:
    assert validate_key_id("  v1  ") == "v1"
    with pytest.raises(TokenEncryptionNotConfiguredError):
        validate_key_id(1)


def test_only_non_empty_strings_are_encrypted() -> None:
    cipher = _cipher()
    for value in ("", None, 123):
        with pytest.raises(TokenEncryptionNotConfiguredError):
            cipher.encrypt(value)  # type: ignore[arg-type]


def test_empty_ciphertext_is_rejected() -> None:
    with pytest.raises(TokenDecryptionError):
        _cipher().decrypt("")


def test_encryption_errors_never_echo_the_plaintext() -> None:
    ciphertext = _cipher().encrypt("super-secret-token")
    other = FernetTokenCipher(SecretStr(Fernet.generate_key().decode()))
    with pytest.raises(TokenDecryptionError) as caught:
        other.decrypt(ciphertext)
    assert "super-secret-token" not in str(caught.value)
