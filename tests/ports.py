import socket
from contextlib import contextmanager


@contextmanager
def reserved_port():
    """Hold the port without listening so connections are refused and nobody can reuse it."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        yield sock.getsockname()[1]
