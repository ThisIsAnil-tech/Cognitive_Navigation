"""Encrypted, integrity-checked on-device storage of the Local User Model (307).

On a phone the key would live in a hardware-backed keystore (Android Keystore,
iOS Secure Enclave, a TEE). Here a device key file stands in for it. The model
is serialised to JSON and sealed with AES-256-GCM, whose authentication tag
detects any tampering; a SHA-256 checksum of the (fixed) base model is bound
in as associated data, so a model sealed for one base-model build is rejected
by another. Nothing is ever transmitted off-device.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .user_model import LocalUserModel

MAGIC = b"COGNAV2"


class IntegrityError(Exception):
    pass


def base_model_digest() -> str:
    """Checksum of the fixed base model (the context-encoder source files)."""
    h = hashlib.sha256()
    here = Path(__file__).parent
    for name in ("context.py", "fusion.py", "confidence.py"):
        h.update((here / name).read_bytes())
    return h.hexdigest()


class DeviceKeystore:
    """Stand-in for a hardware-backed keystore."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(os.urandom(32))
            os.chmod(self.path, 0o600)

    def derive(self, purpose: bytes) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                    info=b"cognav:" + purpose).derive(self.path.read_bytes())


def save_model(model: LocalUserModel, path: str | os.PathLike, keystore: DeviceKeystore) -> None:
    key = keystore.derive(b"local-user-model")
    nonce = os.urandom(12)
    aad = MAGIC + base_model_digest().encode()
    blob = AESGCM(key).encrypt(nonce, json.dumps(model.to_dict()).encode(), aad)
    Path(path).write_bytes(MAGIC + nonce + blob)


def load_model(path: str | os.PathLike, keystore: DeviceKeystore) -> LocalUserModel:
    raw = Path(path).read_bytes()
    if not raw.startswith(MAGIC):
        raise IntegrityError("not a CogNav model file")
    nonce, blob = raw[len(MAGIC):len(MAGIC) + 12], raw[len(MAGIC) + 12:]
    key = keystore.derive(b"local-user-model")
    try:
        data = AESGCM(key).decrypt(nonce, blob, MAGIC + base_model_digest().encode())
    except InvalidTag as e:
        raise IntegrityError("model file failed authentication (tampered or wrong device)") from e
    return LocalUserModel.from_dict(json.loads(data))
