from collections.abc import Callable
from copy import deepcopy

from deephaul.core.canon import request_canon


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def make_client(exchanges: list[dict]) -> Callable[[str, dict], dict]:
    script = iter(deepcopy(exchanges))

    def rpc(method, params):
        row = next(script, None)
        if row is None or row["method"] != method or request_canon(row["params"]) != request_canon(params):
            raise AssertionError(f"unexpected request for {method}")
        if "error" in row:
            raise RpcError(**row["error"])
        return row["result"]
    return rpc
