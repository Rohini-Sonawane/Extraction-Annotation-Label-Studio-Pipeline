"""
One persistent SSH connection to the GPU server (paramiko), reused for every command.

The server throttles repeated logins ("banner exchange", "Connection closed"), so:
  * connect once, keep the connection, reconnect only when it has dropped
  * on a refused login, wait 60-90 s before trying again
Hosts are SSH aliases from ~/.ssh/config, tried in order (e.g. a local-network alias first, then the
public one). The alias names are set in config.yaml -> ssh_hosts; the defaults are `gpu-lan`, `gpu`.
Key-based login only: no password is ever read, stored or printed.
"""
from __future__ import annotations

import random
import threading
import time
from pathlib import Path

import paramiko

HOSTS = ("gpu-lan", "gpu")
SSH_DIR = Path.home() / ".ssh"


class Remote:
    def __init__(self, hosts=HOSTS, log=print):
        self.hosts = hosts
        self.log = log
        self.client: paramiko.SSHClient | None = None
        self.host = None
        self._lock = threading.Lock()
        self._cfg = paramiko.SSHConfig.from_path(str(SSH_DIR / "config"))

    # ------------------------------------------------------------------ connection
    def _try(self, alias, timeout):
        c = self._cfg.lookup(alias)
        cl = paramiko.SSHClient()
        cl.load_host_keys(str(SSH_DIR / "known_hosts")) if (SSH_DIR / "known_hosts").exists() else None
        cl.set_missing_host_key_policy(paramiko.RejectPolicy())   # never trust an unknown server key
        key = [str(Path(k).expanduser()) for k in c.get("identityfile", [])]
        cl.connect(c["hostname"], port=int(c.get("port", 22)), username=c.get("user"),
                   key_filename=key or None, look_for_keys=not key, allow_agent=False,
                   timeout=timeout, banner_timeout=timeout, auth_timeout=timeout)
        cl.get_transport().set_keepalive(30)
        return cl

    def connect(self, max_wait_s=600):
        """Connect (LAN first, then WAN). Backs off 60-90 s when the server refuses."""
        t_end = time.time() + max_wait_s
        while True:
            last = None
            for alias in self.hosts:
                try:
                    self.client = self._try(alias, timeout=6 if alias.endswith("lan") else 20)
                    self.host = alias
                    self.log(f"connected to {alias}")
                    return self
                except paramiko.ssh_exception.SSHException as e:
                    last = e
                    if "not found in known_hosts" in str(e) or "Server" in str(e) and "not found" in str(e):
                        raise RuntimeError(f"{alias}: server key unknown. Run `ssh {alias} echo ok` once in a "
                                           f"terminal and accept the key, then retry.") from e
                except (OSError, EOFError) as e:
                    last = e
            if time.time() > t_end:
                raise ConnectionError(f"cannot reach the server: {last}")
            wait = random.uniform(60, 90)
            self.log(f"server refused ({type(last).__name__}: {last}); retrying in {wait:.0f} s")
            time.sleep(wait)

    def alive(self):
        t = self.client.get_transport() if self.client else None
        return bool(t and t.is_active())

    def ensure(self):
        if not self.alive():
            self.connect()
        return self

    def close(self):
        if self.client:
            self.client.close()
        self.client = None

    # ------------------------------------------------------------------ commands
    def run(self, cmd: str, stdin: bytes | str | None = None, timeout=300, binary=False):
        """Run one command on the server. Returns (exit code, stdout, stderr)."""
        with self._lock:
            for attempt in (1, 2):
                self.ensure()
                try:
                    i, o, e = self.client.exec_command(cmd, timeout=timeout)
                    if stdin is not None:
                        data = stdin.encode() if isinstance(stdin, str) else stdin
                        if data.startswith(b"\xef\xbb\xbf"):          # strip a BOM, bash chokes on it
                            data = data[3:]
                        i.write(data.replace(b"\r\n", b"\n"))
                    i.channel.shutdown_write()
                    out, err = o.read(), e.read()
                    rc = o.channel.recv_exit_status()
                    return rc, (out if binary else out.decode("utf-8", "replace")), err.decode("utf-8", "replace")
                except (paramiko.ssh_exception.SSHException, EOFError, OSError):
                    if attempt == 2:
                        raise
                    self.close()                                     # dropped: reconnect once

    def bash(self, script: str, *args, timeout=300, binary=False):
        """Run a bash script (text) on the server, with positional args."""
        quoted = " ".join("'" + str(a).replace("'", "'\\''") + "'" for a in args)
        return self.run(f"bash -s -- {quoted}", stdin=script, timeout=timeout, binary=binary)

    def read_bytes(self, remote_path: str) -> bytes:
        """Read a server file into memory (same connection; nothing is written locally)."""
        with self._lock:
            self.ensure()
            sftp = self.client.open_sftp()
            try:
                with sftp.open(remote_path, "rb") as f:
                    f.prefetch()          # pipelined reads; plain read() is ~0.3 MB/s on this link
                    return f.read()
            finally:
                sftp.close()

    def forward(self, local_port: int, remote_port: int, remote_host="127.0.0.1"):
        """Tunnel localhost:local_port -> server remote_host:remote_port over THIS connection
        (no extra SSH login). Runs in background threads until the process ends."""
        import select
        import socket
        import socketserver

        remote = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                remote.ensure()
                try:
                    chan = remote.client.get_transport().open_channel(
                        "direct-tcpip", (remote_host, remote_port), self.request.getpeername())
                except Exception:
                    return
                try:
                    while True:
                        r, _, _ = select.select([self.request, chan], [], [], 60)
                        if self.request in r:
                            data = self.request.recv(65536)
                            if not data:
                                break
                            chan.sendall(data)
                        if chan in r:
                            data = chan.recv(65536)
                            if not data:
                                break
                            self.request.sendall(data)
                finally:
                    chan.close()

        class Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

        srv = Server(("127.0.0.1", local_port), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def put_text(self, remote_path: str, text: str, mode=0o755):
        with self._lock:
            self.ensure()
            sftp = self.client.open_sftp()
            try:
                with sftp.open(remote_path, "w") as f:
                    f.write(text.replace("\r\n", "\n").lstrip("﻿"))
                sftp.chmod(remote_path, mode)
            finally:
                sftp.close()


if __name__ == "__main__":
    r = Remote().connect()
    print(r.run("echo ok; hostname")[1])
