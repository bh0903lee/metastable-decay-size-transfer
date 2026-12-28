"""Files of a training run: one checkpoint per epoch, never overwritten, atomic writes."""
import hashlib
import io
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(path, data, new=True):
    """Write bytes to a temporary file, fsync, then give it its name; new=True refuses an existing name."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if new:
        os.link(tmp, path)                                      # fails when the name exists
        os.unlink(tmp)
    else:
        os.replace(tmp, path)
    d = os.open(path.parent, os.O_RDONLY)
    os.fsync(d)
    os.close(d)


def put_json(path, v, new=True):
    put(path, (json.dumps(v, indent=1, allow_nan=False) + "\n").encode(), new)


def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=(n[0], n[1].tolist(), *n[2:]), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state((s["numpy"][0], np.array(s["numpy"][1], np.uint32), *s["numpy"][2:]))
    torch.set_rng_state(s["torch"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


class Run:
    """results/models/<candidate>/<name>: config and data manifest first, epochs while training, best/last/sums at the end."""

    def __init__(self, path, config, manifest, env):
        self.p = Path(path)
        self.ck = self.p / "checkpoints"
        self.ck.mkdir(parents=True, exist_ok=True)
        body = json.dumps(config, sort_keys=True)
        self.config_sha = hashlib.sha256(body.encode()).hexdigest()
        for name, v in (("config.json", config), ("data_manifest.json", manifest), ("env.json", env)):
            f = self.p / name
            if not f.exists():
                put_json(f, v)
            elif name != "env.json" and json.loads(f.read_text()) != json.loads(json.dumps(v)):
                raise SystemExit(f"{f} belongs to another run")
            elif name == "env.json" and json.loads(f.read_text())["code"] != env["code"]:
                raise SystemExit(f"{f}: the code changed since the run started")

    def file(self, epoch):
        return self.ck / f"epoch_{epoch:04d}.pt"

    def last(self):
        """The newest checkpoint (None for a new run)."""
        n = len(list(self.ck.glob("epoch_*.pt")))
        if n and not self.file(n - 1).exists():
            raise SystemExit(f"{self.ck}: epochs are missing")
        return self.load(n - 1) if n else None

    def load(self, epoch):
        c = torch.load(self.file(epoch), map_location="cpu", weights_only=False)
        if c["config_sha"] != self.config_sha or c["epoch"] != epoch:
            raise SystemExit(f"{self.file(epoch)} belongs to another run")
        return c

    def save(self, epoch, state, history):
        b = io.BytesIO()
        torch.save(dict(state, epoch=epoch, history=history, rng=rng_state(), config_sha=self.config_sha), b)
        put(self.file(epoch), b.getvalue())
        put(self.p / "metrics.jsonl", "".join(json.dumps(x) + "\n" for x in history).encode(), new=False)

    def finish(self, best, last, history):
        put(self.p / "metrics.jsonl", "".join(json.dumps(x) + "\n" for x in history).encode(), new=False)
        for name, e in (("best.json", best), ("last.json", last)):
            v = dict(file=f"checkpoints/{self.file(e).name}", epoch=e, sha256=sha(self.file(e)))
            if not (self.p / name).exists():
                put_json(self.p / name, v)
            elif json.loads((self.p / name).read_text()) != v:
                raise SystemExit(f"{self.p / name} names another epoch")
        names = sorted(str(f.relative_to(self.p)) for f in self.p.rglob("*")
                       if f.is_file() and f.name != "SHA256SUMS" and not f.name.startswith("."))
        put(self.p / "SHA256SUMS", "".join(f"{sha(self.p / k)}  {k}\n" for k in names).encode(), new=False)
