"""
engine/cache.py
===============
Modular translation caching subsystem.
Provides abstract TranslationCache interface, JSONFileCache with atomic writes and TTL,
EncryptedFileCache for encrypted-at-rest persistence, and NullCache for ephemeral sessions.
"""

import base64
import getpass
import hashlib
import json
import logging
import os
import platform
import re
import secrets
import subprocess
import sys
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import Any

try:
    from cryptography.fernet import Fernet, InvalidToken
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    HAS_CRYPTOGRAPHY = True
except ImportError:
    HAS_CRYPTOGRAPHY = False
    Fernet = None
    InvalidToken = Exception
    PBKDF2HMAC = None
    hashes = None

CACHE_TTL_DAYS = 30
CACHE_SALT_DEFAULT = b"offline-doc-translator-cache-salt-v1"
CACHE_SALT_V2 = b"offline-doc-translator-cache-salt-v2"
_DERIVED_KEY_MEMO: dict[bytes, bytes] = {}


class CachePolicy(str, Enum):
    """Explicit cache storage policy."""

    ENCRYPTED_PERSISTENT = "encrypted_persistent"
    MEMORY_ONLY = "memory_only"
    PLAINTEXT_PERSISTENT = "plaintext_persistent"


def _set_private_permissions(path: str, is_dir: bool = False) -> None:
    """Restricts file or directory permissions to the current user on POSIX systems."""
    if os.name != "posix":
        return
    try:
        os.chmod(path, 0o700 if is_dir else 0o600)
    except OSError:
        pass


def _read_os_machine_id() -> str:
    """Reads a stable OS-level machine identifier on Windows, Linux, or macOS."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as rk:
                guid, _ = winreg.QueryValueEx(rk, "MachineGuid")
                if guid and str(guid).strip():
                    return str(guid).strip()
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        for candidate in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                if os.path.isfile(candidate):
                    with open(candidate, encoding="utf-8") as f:
                        val = f.read().strip()
                    if val:
                        return val
            except OSError:
                pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            match = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', out)
            if match:
                return match.group(1).strip()
        except Exception:
            pass
    return ""


def _get_user_seed_path() -> str:
    """Returns the per-user private seed file path used to harden machine cache keys."""
    env_key_file = os.environ.get("TRANSLATION_CACHE_KEY_FILE")
    if env_key_file:
        return os.path.abspath(env_key_file)

    env_cache_dir = os.environ.get("TRANSLATION_CACHE_DIR")
    if env_cache_dir:
        return os.path.join(os.path.abspath(env_cache_dir), ".cache_key_seed")

    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return os.path.join(os.environ["LOCALAPPDATA"], "OfflineDocumentTranslator", ".cache_key_seed")

    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base_cfg = os.path.abspath(xdg_config) if xdg_config else os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base_cfg, "OfflineDocumentTranslator", ".cache_key_seed")


def _get_or_create_user_seed() -> str:
    """Loads or atomically creates a 0600 per-user random seed for key derivation."""
    seed_path = _get_user_seed_path()
    try:
        if os.path.isfile(seed_path):
            with open(seed_path, encoding="utf-8") as f:
                existing = f.read().strip()
            if len(existing) >= 32:
                _set_private_permissions(seed_path, is_dir=False)
                return existing
    except OSError:
        pass

    new_seed = secrets.token_hex(32)
    seed_dir = os.path.dirname(os.path.abspath(seed_path))
    temp_file = None
    try:
        os.makedirs(seed_dir, exist_ok=True)
        _set_private_permissions(seed_dir, is_dir=True)
        fd, temp_file = tempfile.mkstemp(prefix=".cache_key_seed_", suffix=".tmp", dir=seed_dir)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(new_seed)
        _set_private_permissions(temp_file, is_dir=False)
        os.replace(temp_file, seed_path)
        temp_file = None
        _set_private_permissions(seed_path, is_dir=False)
        return new_seed
    except OSError as err:
        logging.debug("Could not persist per-user cache seed at '%s': %s", seed_path, err)
        return ""
    finally:
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except OSError:
                pass


def derive_legacy_machine_key(salt: bytes | None = None) -> bytes:
    """
    Legacy v1 machine-bound Fernet key derivation (retained strictly for transparent
    non-destructive migration of existing encrypted caches).
    """
    if not HAS_CRYPTOGRAPHY or PBKDF2HMAC is None or hashes is None:
        raise RuntimeError("The 'cryptography' library is required to derive a Fernet key.")

    parts = []
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as rk:
                guid, _ = winreg.QueryValueEx(rk, "MachineGuid")
                parts.append(str(guid))
        except Exception:
            pass

    try:
        parts.append(str(uuid.getnode()))
    except Exception:
        pass

    parts.append(platform.node() or os.environ.get("COMPUTERNAME", ""))
    parts.append(getpass.getuser() or os.environ.get("USERNAME", ""))

    material = ":".join(parts).encode("utf-8")
    effective_salt = salt or CACHE_SALT_DEFAULT

    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=effective_salt,
        iterations=100_000,
    )
    return base64.urlsafe_b64encode(kdf.derive(material))


def derive_machine_key(salt: bytes | None = None) -> bytes:
    """
    Derives a deterministic, machine- and user-bound 32-byte urlsafe base64 Fernet key.
    Uses OS machine identity (Windows MachineGuid, Linux /etc/machine-id, macOS IOPlatformUUID),
    current OS user identity, and a 0600 per-user random seed hashed via PBKDF2HMAC (SHA-256).
    """
    if not HAS_CRYPTOGRAPHY or PBKDF2HMAC is None or hashes is None:
        raise RuntimeError("The 'cryptography' library is required to derive a Fernet key.")

    parts = []
    machine_id = _read_os_machine_id()
    if machine_id:
        parts.append(f"mid:{machine_id}")

    if hasattr(os, "getuid"):
        try:
            parts.append(f"uid:{os.getuid()}")
        except Exception:
            pass

    parts.append(getpass.getuser() or os.environ.get("USERNAME", ""))

    if not machine_id:
        parts.append(platform.node() or os.environ.get("COMPUTERNAME", ""))
        try:
            parts.append(str(uuid.getnode()))
        except Exception:
            pass

    user_seed = _get_or_create_user_seed()
    if user_seed:
        parts.append(f"seed:{user_seed}")

    material = ":".join(parts).encode("utf-8")
    effective_salt = salt or CACHE_SALT_V2
    cache_id = hashlib.sha256(effective_salt + b"\x00" + material).digest()
    cached_key = _DERIVED_KEY_MEMO.get(cache_id)
    if cached_key is not None:
        return cached_key

    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=effective_salt,
        iterations=100_000,
    )
    derived = base64.urlsafe_b64encode(kdf.derive(material))
    _DERIVED_KEY_MEMO[cache_id] = derived
    return derived


def derive_fernet_key(
    key_material: str | bytes | None = None,
    salt: bytes | None = None,
) -> bytes:
    """
    Normalizes or derives a valid 32-byte urlsafe base64-encoded Fernet key.
    - If key_material is None, calls derive_machine_key(salt).
    - If key_material is already a 44-byte urlsafe base64 string/bytes decodable to 32 bytes, returns it as bytes.
    - If key_material is raw 32 bytes, returns base64.urlsafe_b64encode(key_material).
    - Otherwise, treats key_material as a passphrase and derives a 32-byte key via PBKDF2HMAC.
    """
    if not HAS_CRYPTOGRAPHY:
        raise RuntimeError("The 'cryptography' library is required to derive a Fernet key.")

    if key_material is None:
        return derive_machine_key(salt=salt)

    if isinstance(key_material, str):
        key_material = key_material.encode("utf-8")

    # If it's already a 44-byte base64url Fernet key
    if len(key_material) == 44:
        try:
            decoded = base64.urlsafe_b64decode(key_material)
            if len(decoded) == 32:
                return key_material
        except Exception:
            pass

    # If it's 32 raw bytes
    if len(key_material) == 32:
        return base64.urlsafe_b64encode(key_material)

    salt = salt or CACHE_SALT_DEFAULT
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=100_000,
    )
    return base64.urlsafe_b64encode(kdf.derive(key_material))


class TranslationCache(ABC):
    """Abstract base class defining the contract for translation caches."""

    @abstractmethod
    def get(self, key: str, direction: str, fingerprint: str, mode: str = "default") -> str | None:
        """Retrieves a cached translation by key, direction, configuration fingerprint, and mode."""
        pass

    @abstractmethod
    def put(self, key: str, direction: str, fingerprint: str, value: str, mode: str = "default") -> None:
        """Stores a translated string in cache."""
        pass

    @abstractmethod
    def delete(self, key: str, direction: str, fingerprint: str, mode: str = "default") -> bool:
        """Deletes an entry from cache (e.g., if placeholders were invalidated). Returns True if deleted."""
        pass

    @abstractmethod
    def save(self, log_cb: Callable[[str], None] | None = None) -> None:
        """Persists cache changes to storage if applicable."""
        pass

    @abstractmethod
    def clear(self, log_cb: Callable[[str], None] | None = None) -> None:
        """Wipes all cached entries."""
        pass

    @abstractmethod
    def load(self, direction: str | None = None) -> None:
        """Loads cached entries from persistent storage."""
        pass

    @abstractmethod
    def record_access(
        self, key: str, direction: str, fingerprint: str, mode: str = "default", timestamp: float | None = None
    ) -> None:
        """Records the last access time of an entry for TTL pruning."""
        pass

    @abstractmethod
    def prune(self, now: float | None = None) -> int:
        """Removes expired entries according to TTL policy. Returns number of pruned entries."""
        pass

    @staticmethod
    def _cleanup_migrated_legacy_file(
        legacy_path: str,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        """
        Safely deletes the migrated plaintext legacy cache file and any lingering
        adjacent .bak backup files to ensure no plaintext translation data remains
        beside the user's documents.
        """
        try:
            if os.path.exists(legacy_path):
                os.remove(legacy_path)
                if log_cb:
                    log_cb(f"Migrated legacy cache and removed plaintext file: {os.path.basename(legacy_path)}")
                logging.info("Deleted plaintext legacy cache '%s' after successful migration.", legacy_path)
        except Exception as rm_err:
            logging.warning("Could not delete legacy cache file '%s': %s", legacy_path, rm_err)

        # Also purge any lingering .bak files for this cache in the legacy directory
        try:
            legacy_dir = os.path.dirname(os.path.abspath(legacy_path))
            legacy_base = os.path.basename(legacy_path)
            if os.path.exists(legacy_dir):
                for fname in os.listdir(legacy_dir):
                    if (
                        fname.startswith(legacy_base + ".bak.")
                        or fname.startswith(".translation_cache")
                        or fname.startswith("translation_cache")
                    ) and ".bak" in fname:
                        bak_path = os.path.join(legacy_dir, fname)
                        if os.path.isfile(bak_path):
                            try:
                                os.remove(bak_path)
                                logging.info("Purged lingering legacy cache backup '%s'.", bak_path)
                            except OSError:
                                pass
        except Exception as e:
            logging.warning("Error cleaning lingering backup files in '%s': %s", legacy_path, e)


class JSONFileCache(TranslationCache):
    """
    JSON file-backed persistent cache with atomic replacement and TTL pruning.
    Maintains exact schema compatibility:
    {
        "_meta": {"last_prune": float},
        "_timestamps": {"<mode>|<direction>|<fingerprint>|<key>": float},
        "<mode>": {
            "<direction>": {
                "<fingerprint>": {
                    "<key>": "<translated_text>"
                }
            }
        }
    }
    """

    def __init__(
        self,
        cache_file: str = "translation_cache.json",
        ttl_days: int = CACHE_TTL_DAYS,
        legacy_candidates: list[str] | None = None,
    ):
        self.cache_file = cache_file
        self.ttl_days = ttl_days
        self.legacy_candidates = list(legacy_candidates) if legacy_candidates else []
        self._migrated_from_legacy: str | None = None
        self._data: dict[str, Any] = {}
        self._loaded: bool = False

    @property
    def data(self) -> dict[str, Any]:
        """Direct access to internal dict for backward compatibility."""
        return self._data

    @data.setter
    def data(self, new_data: dict[str, Any]) -> None:
        self._data = new_data
        self._loaded = True

    def load(self, direction: str | None = None, legacy_candidates: list[str] | None = None) -> None:
        """Loads cache file from disk, automatically triggering once-per-day TTL prune."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {}
        else:
            candidates: list[str] = []
            if legacy_candidates:
                candidates.extend(legacy_candidates)
            candidates.extend(self.legacy_candidates)
            migrated = False
            for legacy_path in candidates:
                if (
                    legacy_path
                    and os.path.exists(legacy_path)
                    and os.path.isfile(legacy_path)
                    and os.path.abspath(legacy_path) != os.path.abspath(self.cache_file)
                ):
                    try:
                        with open(legacy_path, encoding="utf-8") as f:
                            self._data = json.load(f)
                        self._migrated_from_legacy = legacy_path
                        migrated = True
                        break
                    except Exception:
                        pass
            if not migrated:
                self._data = {}
        self._loaded = True

        # Prune stale entries at most once per day
        meta = self._data.get("_meta", {})
        last_prune = meta.get("last_prune", 0)
        now = time.time()
        if now - last_prune > 86400:
            pruned = self.prune(now)
            self._data.setdefault("_meta", {})["last_prune"] = now
            if pruned > 0:
                self.save()

    def get_bucket(self, direction: str, fingerprint: str, mode: str = "default") -> dict[str, str]:
        """Returns the dictionary bucket corresponding to mode, direction, and fingerprint."""
        mode_cache = self._data.setdefault(mode, {})
        direction_cache = mode_cache.setdefault(direction, {})
        return direction_cache.setdefault(fingerprint, {})

    def get(self, key: str, direction: str, fingerprint: str, mode: str = "default") -> str | None:
        bucket = self.get_bucket(direction, fingerprint, mode)
        return bucket.get(key)

    def put(self, key: str, direction: str, fingerprint: str, value: str, mode: str = "default") -> None:
        bucket = self.get_bucket(direction, fingerprint, mode)
        bucket[key] = value
        self.record_access(key, direction, fingerprint, mode)

    def delete(self, key: str, direction: str, fingerprint: str, mode: str = "default") -> bool:
        bucket = self.get_bucket(direction, fingerprint, mode)
        if key in bucket:
            del bucket[key]
            compound_key = f"{mode}|{direction}|{fingerprint}|{key}"
            if "_timestamps" in self._data and compound_key in self._data["_timestamps"]:
                del self._data["_timestamps"][compound_key]
            return True
        return False

    def record_access(
        self, key: str, direction: str, fingerprint: str, mode: str = "default", timestamp: float | None = None
    ) -> None:
        compound_key = f"{mode}|{direction}|{fingerprint}|{key}"
        timestamps = self._data.setdefault("_timestamps", {})
        timestamps[compound_key] = timestamp if timestamp is not None else time.time()

    def prune(self, now: float | None = None) -> int:
        if now is None:
            now = time.time()
        cutoff = now - (self.ttl_days * 86400)
        timestamps = self._data.setdefault("_timestamps", {})

        # Populate timestamps for untracked entries
        for mode_key in list(self._data.keys()):
            if mode_key.startswith("_"):
                continue
            mode_dict = self._data.get(mode_key)
            if not isinstance(mode_dict, dict):
                continue
            for dir_key, dir_dict in mode_dict.items():
                if not isinstance(dir_dict, dict):
                    continue
                for fp_key, fp_dict in dir_dict.items():
                    if not isinstance(fp_dict, dict):
                        continue
                    for k in list(fp_dict.keys()):
                        ck = f"{mode_key}|{dir_key}|{fp_key}|{k}"
                        if ck not in timestamps:
                            timestamps[ck] = now

        stale_keys = [k for k, ts in timestamps.items() if ts < cutoff]
        pruned_count = 0
        for ck in stale_keys:
            timestamps.pop(ck, None)
            parts = ck.split("|", 3)
            if len(parts) == 4:
                m, d, fp, k = parts
                bucket = self._data.get(m, {}).get(d, {}).get(fp, {})
                if isinstance(bucket, dict) and k in bucket:
                    bucket.pop(k, None)
                    pruned_count += 1

        # Clean up empty branches
        for mode_key in list(self._data.keys()):
            if mode_key.startswith("_"):
                continue
            mode_dict = self._data.get(mode_key)
            if isinstance(mode_dict, dict):
                for dir_key in list(mode_dict.keys()):
                    dir_dict = mode_dict.get(dir_key)
                    if isinstance(dir_dict, dict):
                        for fp_key in list(dir_dict.keys()):
                            fp_dict = dir_dict.get(fp_key)
                            if isinstance(fp_dict, dict) and not fp_dict:
                                dir_dict.pop(fp_key, None)
                        if not dir_dict:
                            mode_dict.pop(dir_key, None)
                if not mode_dict:
                    self._data.pop(mode_key, None)

        return pruned_count

    def save(self, log_cb: Callable[[str], None] | None = None) -> None:
        cache_dir = os.path.dirname(os.path.abspath(self.cache_file))
        temp_file = None
        try:
            os.makedirs(cache_dir, exist_ok=True)
            _set_private_permissions(cache_dir, is_dir=True)
            fd, temp_file = tempfile.mkstemp(prefix=".translation_cache_", suffix=".tmp", dir=cache_dir)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            _set_private_permissions(temp_file, is_dir=False)
            os.replace(temp_file, self.cache_file)
            temp_file = None
            _set_private_permissions(self.cache_file, is_dir=False)

            # If this save was preceded by a legacy cache migration, delete the plaintext legacy file
            if self._migrated_from_legacy:
                if os.path.exists(self._migrated_from_legacy) and os.path.abspath(
                    self._migrated_from_legacy
                ) != os.path.abspath(self.cache_file):
                    try:
                        if os.path.exists(self.cache_file) and os.path.getsize(self.cache_file) > 0:
                            self._cleanup_migrated_legacy_file(self._migrated_from_legacy, log_cb=log_cb)
                    except Exception as clean_err:
                        logging.warning(
                            "Could not clean legacy cache file '%s': %s", self._migrated_from_legacy, clean_err
                        )
                self._migrated_from_legacy = None
        except Exception as e:
            if log_cb:
                log_cb(f"[!] Warning: Failed to save translation cache: {e}")
        finally:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass

    def clear(self, log_cb: Callable[[str], None] | None = None) -> None:
        self._data = {}
        self.save(log_cb=log_cb)


class NullCache(TranslationCache):
    """No-op cache for privacy-sensitive environments or zero-persistence test runs."""

    def get(self, key: str, direction: str, fingerprint: str, mode: str = "default") -> str | None:
        return None

    def put(self, key: str, direction: str, fingerprint: str, value: str, mode: str = "default") -> None:
        pass

    def delete(self, key: str, direction: str, fingerprint: str, mode: str = "default") -> bool:
        return False

    def save(self, log_cb: Callable[[str], None] | None = None) -> None:
        pass

    def clear(self, log_cb: Callable[[str], None] | None = None) -> None:
        pass

    def load(self, direction: str | None = None) -> None:
        pass

    def record_access(
        self, key: str, direction: str, fingerprint: str, mode: str = "default", timestamp: float | None = None
    ) -> None:
        pass

    def prune(self, now: float | None = None) -> int:
        return 0

    def get_bucket(self, direction: str, fingerprint: str, mode: str = "default") -> dict[str, str]:
        return {}


class EncryptedFileCache(JSONFileCache):
    """
    Encrypted file-backed persistent translation cache.
    Uses cryptography.fernet with a machine-derived or user-specified key to encrypt
    the cache at rest. Transparently handles atomic writes, TTL pruning, and falls back
    to plaintext JSON if cryptography is unavailable or when reading legacy cache files.
    """

    def __init__(
        self,
        cache_file: str = "translation_cache.enc",
        key: str | bytes | None = None,
        ttl_days: int = CACHE_TTL_DAYS,
        fallback_to_plain: bool = False,
        legacy_candidates: list[str] | None = None,
    ):
        super().__init__(cache_file=cache_file, ttl_days=ttl_days, legacy_candidates=legacy_candidates)
        self.key = key
        self.fallback_to_plain = fallback_to_plain
        self.fernet: Any | None = None
        self._fallback_fernets: list[Any] = []
        self._uses_auto_machine_key: bool = False
        self._crypto_available: bool = HAS_CRYPTOGRAPHY
        self._migrated_from_legacy: str | None = None

        if HAS_CRYPTOGRAPHY:
            try:
                key_material = key if key is not None else os.environ.get("TRANSLATION_CACHE_KEY")
                self._uses_auto_machine_key = key_material is None
                self._derived_key: bytes | None = derive_fernet_key(key_material)
                self.fernet = Fernet(self._derived_key)
                self._legacy_fallbacks_loaded = False
            except Exception as e:
                if not fallback_to_plain:
                    raise
                logging.warning("[!] Failed to initialize cache encryption (%s); falling back to plaintext.", e)
                self.fernet = None
        else:
            if not fallback_to_plain:
                raise RuntimeError(
                    "The 'cryptography' library is required for EncryptedFileCache but is not installed."
                )
            logging.warning(
                "[!] 'cryptography' library is not available; EncryptedFileCache operating in plaintext fallback mode."
            )

    def _decrypt_with_fallbacks(self, raw_bytes: bytes) -> tuple[bytes | None, bool]:
        """Attempts decryption with primary key, then legacy keys. Returns (plaintext_bytes, used_legacy)."""
        if self.fernet is None:
            return None, False
        try:
            return self.fernet.decrypt(raw_bytes), False
        except (InvalidToken, Exception):
            if self._uses_auto_machine_key and not getattr(self, "_legacy_fallbacks_loaded", True):
                self._legacy_fallbacks_loaded = True
                try:
                    legacy_key = derive_legacy_machine_key()
                    if legacy_key != getattr(self, "_derived_key", None):
                        self._fallback_fernets.append(Fernet(legacy_key))
                except Exception:
                    pass
            for fb_fernet in self._fallback_fernets:
                try:
                    return fb_fernet.decrypt(raw_bytes), True
                except (InvalidToken, Exception):
                    continue
        return None, False

    def _backup_unreadable_encrypted_file(self, raw_bytes: bytes) -> str | None:
        """Preserves undecryptable encrypted bytes (never plaintext) before resetting."""
        if not raw_bytes:
            return None
        backup_path = f"{self.cache_file}.unreadable.{int(time.time())}.bak"
        try:
            cache_dir = os.path.dirname(os.path.abspath(backup_path))
            os.makedirs(cache_dir, exist_ok=True)
            _set_private_permissions(cache_dir, is_dir=True)
            fd, temp_file = tempfile.mkstemp(prefix=".unreadable_cache_", suffix=".tmp", dir=cache_dir)
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            _set_private_permissions(temp_file, is_dir=False)
            os.replace(temp_file, backup_path)
            _set_private_permissions(backup_path, is_dir=False)
            return backup_path
        except OSError:
            return None

    def load(self, direction: str | None = None, legacy_candidates: list[str] | None = None) -> None:
        """Loads and decrypts cache file from disk, automatically triggering once-per-day TTL prune."""
        needs_immediate_reencrypt = False
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "rb") as f:
                    raw_bytes = f.read()

                if not raw_bytes:
                    self._data = {}
                elif self.fernet is not None:
                    stripped = raw_bytes.lstrip()
                    # Backward compatibility: if the file is plaintext JSON, load it directly
                    if stripped.startswith(b"{") or stripped.startswith(b"["):
                        self._data = json.loads(raw_bytes.decode("utf-8"))
                        self._migrated_from_legacy = self.cache_file
                    else:
                        decrypted, used_legacy = self._decrypt_with_fallbacks(raw_bytes)
                        if decrypted is not None:
                            self._data = json.loads(decrypted.decode("utf-8"))
                            if used_legacy:
                                needs_immediate_reencrypt = True
                                logging.info(
                                    "Migrated cache '%s' from legacy machine key; re-encrypting with v2 key.",
                                    self.cache_file,
                                )
                        else:
                            backup_path = None
                            if self._uses_auto_machine_key:
                                backup_path = self._backup_unreadable_encrypted_file(raw_bytes)
                            logging.warning(
                                "[!] Warning: Failed to decrypt cache file '%s'%s. Initializing fresh cache.",
                                self.cache_file,
                                f" (encrypted backup saved to '{backup_path}')" if backup_path else "",
                            )
                            self._data = {}
                else:
                    self._data = json.loads(raw_bytes.decode("utf-8"))
            except Exception as e:
                logging.warning("[!] Warning: Failed to load cache file '%s': %s", self.cache_file, e)
                self._data = {}
        else:
            # Check for legacy plaintext or document-adjacent cache files for migration
            all_candidates: list[str] = []
            if legacy_candidates:
                all_candidates.extend(legacy_candidates)
            all_candidates.extend(self.legacy_candidates)

            base, ext = os.path.splitext(self.cache_file)
            if ext != ".json":
                all_candidates.append(base + ".json")
            cache_dir = os.path.dirname(os.path.abspath(self.cache_file))
            all_candidates.append(os.path.join(cache_dir, ".translation_cache.json"))
            all_candidates.append(os.path.join(cache_dir, "translation_cache.json"))
            all_candidates.append(os.path.join(cache_dir, ".translation_cache.enc"))
            all_candidates.append(os.path.join(cache_dir, "translation_cache.enc"))

            seen = set()
            unique_candidates: list[str] = []
            for c in all_candidates:
                if not c:
                    continue
                norm = os.path.abspath(c)
                if norm != os.path.abspath(self.cache_file) and norm not in seen:
                    seen.add(norm)
                    unique_candidates.append(norm)

            migrated = False
            for legacy_path in unique_candidates:
                if os.path.exists(legacy_path) and os.path.isfile(legacy_path):
                    try:
                        with open(legacy_path, "rb") as f:
                            raw_bytes = f.read()
                        if not raw_bytes:
                            continue
                        stripped = raw_bytes.lstrip()
                        if stripped.startswith(b"{") or stripped.startswith(b"["):
                            self._data = json.loads(raw_bytes.decode("utf-8"))
                        elif self.fernet is not None:
                            decrypted, _ = self._decrypt_with_fallbacks(raw_bytes)
                            if decrypted is None:
                                continue
                            self._data = json.loads(decrypted.decode("utf-8"))
                        else:
                            continue

                        self._migrated_from_legacy = legacy_path
                        logging.info(
                            "Discovered legacy cache '%s'; queued for migration to encrypted format.", legacy_path
                        )
                        migrated = True
                        break
                    except Exception as e:
                        logging.warning("Failed to read legacy cache candidate '%s': %s", legacy_path, e)

            if not migrated:
                self._data = {}

        self._loaded = True

        # Prune stale entries at most once per day
        meta = self._data.get("_meta", {})
        last_prune = meta.get("last_prune", 0)
        now = time.time()
        pruned = 0
        if now - last_prune > 86400:
            pruned = self.prune(now)
            self._data.setdefault("_meta", {})["last_prune"] = now

        if needs_immediate_reencrypt or pruned > 0:
            self.save()

    def save(self, log_cb: Callable[[str], None] | None = None) -> None:
        """Atomically persists encrypted cache payload to disk."""
        cache_dir = os.path.dirname(os.path.abspath(self.cache_file))
        temp_file = None
        try:
            os.makedirs(cache_dir, exist_ok=True)
            _set_private_permissions(cache_dir, is_dir=True)
            fd, temp_file = tempfile.mkstemp(prefix=".translation_cache_enc_", suffix=".tmp", dir=cache_dir)
            plaintext = json.dumps(self._data, ensure_ascii=False, indent=2).encode("utf-8")
            payload = self.fernet.encrypt(plaintext) if self.fernet is not None else plaintext

            with os.fdopen(fd, "wb") as f:
                f.write(payload)
            _set_private_permissions(temp_file, is_dir=False)
            os.replace(temp_file, self.cache_file)
            temp_file = None
            _set_private_permissions(self.cache_file, is_dir=False)

            # If this save was preceded by a legacy cache migration, delete the plaintext legacy file
            if self._migrated_from_legacy:
                if os.path.exists(self._migrated_from_legacy) and os.path.abspath(
                    self._migrated_from_legacy
                ) != os.path.abspath(self.cache_file):
                    try:
                        if os.path.exists(self.cache_file) and os.path.getsize(self.cache_file) > 0:
                            self._cleanup_migrated_legacy_file(self._migrated_from_legacy, log_cb=log_cb)
                    except Exception as clean_err:
                        logging.warning(
                            "Could not clean legacy cache file '%s': %s", self._migrated_from_legacy, clean_err
                        )
                self._migrated_from_legacy = None
        except Exception as e:
            if log_cb:
                log_cb(f"[!] Warning: Failed to save translation cache: {e}")
            logging.warning("[!] Warning: Failed to save translation cache: %s", e)
        finally:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
