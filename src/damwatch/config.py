"""Chargement de la configuration et réglages réseau communs."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_settings(path: Path | None = None) -> dict:
    path = path or ROOT / "configs" / "settings.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def use_system_certificates() -> None:
    """Utilise le magasin de certificats du système, pour Python (requests) et pour GDAL (lecture des COG).

    Nécessaire derrière un proxy/antivirus qui inspecte le TLS : sans cela, les téléchargements échouent
    avec des erreurs de chaîne de certificats. La vérification TLS reste active.
    """
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    # Conteneurs : bundle exporté depuis l'hôte Windows (monté via docker-compose), s'il existe.
    mounted = Path(os.environ.get("DAMWATCH_CA_BUNDLE", "/nonexistent"))
    if mounted.is_file():
        for var in ("CURL_CA_BUNDLE", "GDAL_CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
            os.environ.setdefault(var, str(mounted))
    elif sys.platform == "win32" and "CURL_CA_BUNDLE" not in os.environ:
        bundle = _windows_ca_bundle()
        os.environ["CURL_CA_BUNDLE"] = str(bundle)
        os.environ["GDAL_CURL_CA_BUNDLE"] = str(bundle)


def _windows_ca_bundle() -> Path:
    """Exporte les autorités de certification Windows (ROOT + CA) + certifi dans un fichier PEM pour libcurl/GDAL."""
    import ssl

    out = ROOT / ".certs" / "ca_bundle.pem"
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    pems = []
    for store in ("ROOT", "CA"):
        for der, encoding, _trust in ssl.enum_certificates(store):
            if encoding == "x509_asn":
                pems.append(ssl.DER_cert_to_PEM_cert(der))
    try:
        import certifi

        pems.append(Path(certifi.where()).read_text(encoding="ascii"))
    except ImportError:
        pass
    out.write_text("".join(pems), encoding="ascii")
    return out
