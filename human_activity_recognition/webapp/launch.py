"""Starts the web application and opens the browser. Called by start.sh and start.bat.

  (no option)   only this computer can open the page:  http://localhost:8000
  --share       devices in the same Wi-Fi can open it: https://<address>:8000, protected by an access code
  --public      for a server or tunnel that adds https itself (see webapp/DEPLOYMENT.md), always with an access code
"""
import argparse
import datetime
import ipaddress
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CERTS = ROOT / "webapp" / ".certs"


def lan_address() -> str:
    """The address of the active network interface. connect() on UDP sends no data."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return ""


def is_our_app(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
            return "live_sessions" in json.load(r)
    except Exception:                                          # noqa: BLE001
        return False


def port_is_free(port: int, host: str) -> bool:
    with socket.socket() as probe:                             # catches programs that listen on localhost only
        probe.settimeout(.3)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            return False
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def certificate(address: str) -> tuple:
    """Self-signed certificate for this address; browsers allow the camera on https pages only."""
    key, cert = CERTS / f"{address}.key", CERTS / f"{address}.pem"
    fresh = cert.exists() and time.time() - cert.stat().st_mtime < 300 * 86400
    if not (fresh and key.exists()):
        openssl = shutil.which("openssl")
        if not openssl:
            sys.exit("Sharing needs the program 'openssl' to create a certificate, and it was not found.")
        CERTS.mkdir(exist_ok=True)
        subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365", "-subj", "/CN=HUMAN AI",
                        "-addext", f"subjectAltName=IP:{address},IP:127.0.0.1,DNS:localhost",
                        "-addext", "extendedKeyUsage=serverAuth", "-keyout", str(key), "-out", str(cert)],
                       check=True, capture_output=True)
        key.chmod(0o600)
    return str(key), str(cert)


def open_when_ready(server, url: str) -> None:
    while not server.started:
        time.sleep(.2)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--share", action="store_true", help="allow devices in the same network")
    parser.add_argument("--public", action="store_true", help="run behind an https proxy, with an access code")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.share and args.public:
        parser.error("choose either --share or --public")
    host = "0.0.0.0" if args.share else os.environ.get("HAR_HOST", "127.0.0.1") if args.public else "127.0.0.1"
    if not (args.share or args.public) and is_our_app(args.port):
        print(f"HUMAN AI is already running at http://localhost:{args.port}")
        if not args.no_browser:
            webbrowser.open(f"http://localhost:{args.port}")
        return
    port = next((p for p in range(args.port, args.port + 20) if port_is_free(p, host)), None)
    if port is None:
        sys.exit(f"Ports {args.port} to {args.port + 19} are all in use. Choose another one with --port.")

    url, tls = f"http://localhost:{port}", {}
    if args.share:
        address = lan_address()
        if not address or ipaddress.ip_address(address).is_loopback:
            sys.exit("No network connection was found. Connect to a Wi-Fi network and try again.")
        key, cert = certificate(address)
        tls = {"ssl_keyfile": key, "ssl_certfile": cert}
        code = os.environ.setdefault("HAR_ACCESS_CODE", f"{secrets.randbelow(10**6):06d}")
        link = f"https://{address}:{port}/?code={code}"
        url = f"https://localhost:{port}/?code={code}"

    if args.public:
        code = os.environ.get("HAR_ACCESS_CODE") or secrets.token_urlsafe(9)
        os.environ["HAR_ACCESS_CODE"] = code
        url = f"http://localhost:{port}/?code={code}"
        tls = {"forwarded_allow_ips": os.environ.get("HAR_PROXY_IPS", "127.0.0.1")}

    print("\n  HUMAN AI - Human Activity Recognition")
    print(f"  This computer:  {url}")
    if args.public:
        print(f"  Access code:    {code}   (visitors add it on the first page)")
    if args.share:
        import qrcode
        print(f"  Other devices:  https://{address}:{port}   access code: {code}")
        print("  They must be in the same Wi-Fi. The browser warns about the certificate, because this computer")
        print("  signed it itself: choose 'Advanced' or 'Show details', then continue to the page.\n")
        qr = qrcode.QRCode(border=1)
        qr.add_data(link)
        qr.print_ascii(invert=True)
    print("  Keep this window open. Press Ctrl+C to stop.\n")
    print("  Loading the model ... (the very first start can take a few minutes)", flush=True)

    import uvicorn
    server = uvicorn.Server(uvicorn.Config("webapp.backend.server:app", host=host, port=port, log_level="warning",
                                           ws_max_size=1_000_000, timeout_graceful_shutdown=3, **tls))
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(server, url), daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    print(f"  Stopped at {datetime.datetime.now():%H:%M}.")


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    main()
