"""Loopback transport for the dev role. Exactly one RPC object per POST body."""
from http.server import BaseHTTPRequestHandler, HTTPServer

from deephaul.core.canon import request_canon
from .rpc import dispatch_bytes, error_frame


def make_http_server(dispatch, port=0):
    if dispatch.role != "dev":
        raise ValueError("HTTP requires the dev role")

    class Handler(BaseHTTPRequestHandler):
        def send_response(self, code, message=None):
            # Keep protocol errors free of host and wall-clock metadata as well.
            self.send_response_only(code, message)

        def do_POST(self):
            if self.path != "/rpc":
                self.send_error(404)
                return
            length = self.headers.get("Content-Length", "")
            if (not length.isascii() or not length.isdecimal() or self.headers.get("Transfer-Encoding")
                    or len(self.headers.get_all("Content-Length")) != 1):
                response = error_frame(-32700)
            else:
                response = dispatch_bytes(dispatch, self.rfile.read(int(length)))
            body = request_canon(response)
            self.send_response_only(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)
