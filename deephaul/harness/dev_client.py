"""Dev-role stdio broker client installed only in the authoring image.

Pass the private broker's binary input/output streams. Each request consumes one
reply. S1's dev role owns seed authorization and episode lifecycle validation.
"""
import os


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class DevClient:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self._id = 0

    @classmethod
    def inherited(cls):
        """Connect to the authoring launcher's dedicated dev-role stdio pipes."""
        return cls(os.fdopen(3, "rb", closefd=False), os.fdopen(4, "wb", closefd=False))

    def request(self, method, params):
        if method not in {"session.hello", "episode.start", "play.act", "episode.finalize"}:
            raise RpcError(-32001, "forbidden method for this role")
        self._id += 1
        request = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        self.writer.write(request_canon(request) + b"\n")
        self.writer.flush()
        data = self.reader.readline()
        if not data.endswith(b"\n"):
            raise EOFError("dev broker closed before its response")
        reply = strict_loads(data)
        if (not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0" or
                type(reply.get("id")) is not int or reply["id"] != self._id):
            raise ValueError("invalid dev broker response")
        if set(reply) == {"jsonrpc", "id", "error"}:
            raise RpcError(**reply["error"])
        if set(reply) != {"jsonrpc", "id", "result"}:
            raise ValueError("invalid dev broker response")
        return reply["result"]
