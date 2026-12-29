"""Disposable Linux interop server. Never imports the orchestration service or user state."""

import datetime as dt
import os
import socket
import tempfile
import time
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from worker import browser_health as health


def certificate(subject, purpose=None, issuer=None):
    now = dt.datetime.now(dt.UTC)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)])
    key = ec.generate_private_key(ec.SECP256R1())
    ca = issuer is None
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name if ca else issuer[0].subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(seconds=10))
        .not_valid_after(now + dt.timedelta(minutes=10))
        .add_extension(
            x509.BasicConstraints(ca=ca, path_length=0 if ca else None), critical=True
        )
        .add_extension(
            x509.KeyUsage(True, False, False, False, False, ca, ca, False, False),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False
        )
    )
    if not ca:
        builder = builder.add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer[1].public_key()),
            critical=False,
        )
        builder = builder.add_extension(
            x509.ExtendedKeyUsage([purpose]), critical=False
        )
        if purpose == ExtendedKeyUsageOID.SERVER_AUTH:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([x509.DNSName(subject)]), critical=False
            )
    return builder.sign(key if ca else issuer[1], hashes.SHA256()), key


def write(folder, name, data):
    with os.fdopen(
        os.open(folder / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as file:
        file.write(data)


def provision(folder):
    pins = {}
    for side, purpose in (
        ("server", ExtendedKeyUsageOID.SERVER_AUTH),
        ("client", ExtendedKeyUsageOID.CLIENT_AUTH),
    ):
        ca = certificate("pilot-" + side)
        write(folder, side + "-ca.pem", ca[0].public_bytes(serialization.Encoding.PEM))
        names = [side] if side == "server" else [side, "unpaired"]
        for name in names:
            cert, key = certificate(
                "panopticat.localhost" if side == "server" else name, purpose, ca
            )
            write(folder, name + ".pem", cert.public_bytes(serialization.Encoding.PEM))
            write(
                folder,
                name + ".key",
                key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                ),
            )
            pins[name] = cert.fingerprint(hashes.SHA256())
    return pins


def context(folder):
    return health.server_context(
        folder / "server.pem", folder / "server.key", folder / "client-ca.pem"
    )


def main():
    if os.environ.get("TEST_ISOLATION") != "1":
        raise SystemExit("Set TEST_ISOLATION=1 to run the disposable fixture")
    with tempfile.TemporaryDirectory(prefix="pc-p41-", dir="/tmp") as tmp:
        root = Path(tmp)
        pins = provision(root)
        ctx = context(root)
        until = time.monotonic() + 120
        with socket.socket(socket.AF_UNIX) as server:
            path = root / "pilot.sock"
            server.bind(str(path))
            path.chmod(0o600)
            server.listen(2)
            print(root, flush=True)
            for _ in range(8):
                if time.monotonic() >= until:
                    break
                server.settimeout(until - time.monotonic())
                try:
                    sock, _ = server.accept()
                except TimeoutError:
                    break
                health.exchange(
                    sock,
                    ctx,
                    pin=pins["client"],
                    permitted=lambda pin, op: (
                        time.monotonic() < until
                        and op == health.OP
                        and pin == pins["client"]
                    ),
                    ready=lambda: True,
                )


if __name__ == "__main__":
    main()
