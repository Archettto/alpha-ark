"""Local inference endpoints for the trainer and forward server."""
import os
import socket
from pathlib import Path, PurePosixPath, PureWindowsPath


def tcp_mode():
    return os.name == 'nt' or os.environ.get('SH_INFER_TCP') == '1'


def endpoint(path):
    """An auto-assigned TCP port is published atomically in the usual .sock file."""
    return Path(path).read_text(encoding='ascii').strip() if tcp_mode() else path


def listen(path, backlog):
    explicit = path.startswith('tcp://')
    if explicit or tcp_mode():
        host, port = path[6:].rsplit(':', 1) if explicit else ('127.0.0.1', '0')
        if host != '127.0.0.1' or not 0 <= int(port) <= 65535 or (explicit and int(port) == 0):
            raise ValueError('expected tcp://127.0.0.1:PORT')
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind((host, int(port)))
            srv.listen(backlog)
            address = 'tcp://127.0.0.1:' + str(srv.getsockname()[1])
            if not explicit:
                tmp = Path(path + '.tmp')
                tmp.write_text(address, encoding='ascii')
                os.replace(tmp, path)
            return srv, address
        except Exception:
            srv.close()
            raise
    path = os.path.abspath(path)
    tmp = Path(path + '.tmp')
    if tmp.is_socket(): tmp.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(tmp))
        srv.listen(backlog)
        os.replace(tmp, path)
        return srv, path
    except Exception:
        srv.close()
        raise


def accept(srv):
    conn, _ = srv.accept()
    if srv.family == socket.AF_INET:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return conn


def read_chunk(conn, view, *, between_batches=False):
    try:
        return conn.recv_into(view)
    except ConnectionResetError as exc:
        # Windows closes worker sockets with RST on process exit. Only a reset
        # before a new header is EOF. Never accept a partial frame as complete.
        if between_batches and getattr(exc, 'winerror', None) == 10054:
            return 0
        raise


def model_path(path):
    # Windows canonicalize() sends a verbatim drive path. For a WSL server
    # resolve the same export through its local mount, never a network share.
    if os.name == 'nt': return path
    p = PureWindowsPath(path.removeprefix('\\\\?\\'))
    if p.is_absolute() and len(p.drive) == 2 and p.drive[1] == ':':
        return str(PurePosixPath('/mnt', p.drive[0].lower(), *p.parts[1:]))
    return path
