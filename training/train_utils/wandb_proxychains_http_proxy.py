from __future__ import annotations

import argparse
import logging
import selectors
import socket
import socketserver
from urllib.parse import urlsplit

HEADER_LIMIT = 64 * 1024
BUFFER_SIZE = 64 * 1024


def _parse_host_port(target: str, default_port: int) -> tuple[str, int]:
    if target.startswith("["):
        host, _, rest = target[1:].partition("]")
        if not rest.startswith(":"):
            return host, default_port
        return host, int(rest[1:])

    if ":" in target:
        host, port = target.rsplit(":", 1)
        return host, int(port)

    return target, default_port


def _read_headers(conn: socket.socket) -> bytes:
    data = bytearray()
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > HEADER_LIMIT:
            raise ValueError("HTTP header too large")
    return bytes(data)


def _relay(left: socket.socket, right: socket.socket) -> None:
    selector = selectors.DefaultSelector()
    selector.register(left, selectors.EVENT_READ, right)
    selector.register(right, selectors.EVENT_READ, left)

    while selector.get_map():
        for key, _ in selector.select(timeout=120):
            source = key.fileobj
            target = key.data
            try:
                data = source.recv(BUFFER_SIZE)
            except OSError:
                data = b""
            if not data:
                selector.unregister(source)
                try:
                    target.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                continue
            try:
                target.sendall(data)
            except OSError:
                return


class ProxyHandler(socketserver.BaseRequestHandler):
    timeout = 30

    def handle(self) -> None:
        self.request.settimeout(self.timeout)
        try:
            raw = _read_headers(self.request)
            if not raw:
                return

            header, _, body = raw.partition(b"\r\n\r\n")
            lines = header.decode("iso-8859-1", errors="replace").split("\r\n")
            method, target, version = lines[0].split(" ", 2)

            if method.upper() == "CONNECT":
                host, port = _parse_host_port(target, 443)
                upstream = socket.create_connection((host, port), timeout=self.timeout)
                self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                with upstream:
                    _relay(self.request, upstream)
                return

            parsed = urlsplit(target)
            if not parsed.scheme or not parsed.hostname:
                self.request.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                return

            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query

            filtered = []
            for line in lines[1:]:
                if not line.lower().startswith("proxy-connection:"):
                    filtered.append(line)

            request = f"{method} {path} {version}\r\n".encode("iso-8859-1")
            request += "\r\n".join(filtered).encode("iso-8859-1") + b"\r\n\r\n" + body

            upstream = socket.create_connection((parsed.hostname, port), timeout=self.timeout)
            with upstream:
                upstream.sendall(request)
                _relay(self.request, upstream)
        except Exception as exc:
            logging.debug("proxy request failed: %s", exc)


class ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    with ThreadingTCPServer((args.host, args.port), ProxyHandler) as server:
        logging.info("wandb proxychains HTTP proxy listening on %s:%s", args.host, args.port)
        server.serve_forever()


if __name__ == "__main__":
    main()
