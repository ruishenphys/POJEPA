"""Pull one sub-dict (default target_encoder) out of a large torch zip checkpoint without loading the rest
(the 16-17 GB V-JEPA checkpoints do not fit in RAM and cannot be mmapped here). Saves {key: state_dict, source: name, source_sha256}.
usage: python -I extract_encoder.py SRC.pt DST.pt [key]"""
import hashlib, io, pickle, sys
import torch

src, dst = sys.argv[1], sys.argv[2]
key = sys.argv[3] if len(sys.argv) > 3 else "target_encoder"
reader = torch._C.PyTorchFileReader(src)
recs = reader.get_all_records()
pkl = [r for r in recs if r.endswith("data.pkl")][0]
prefix = pkl[: -len("data.pkl")]


class Storage:
    def __init__(self, stype, skey, numel):
        self.stype, self.skey, self.numel = stype, skey, numel


class Rebuilt:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, size, stride


class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, *rest: Rebuilt(storage, offset, size, stride)
        return super().find_class(mod, name)

    def persistent_load(self, pid):
        assert pid[0] == "storage", pid
        return Storage(pid[1], pid[2], pid[4])


obj = U(io.BytesIO(reader.get_record(pkl))).load()
print("top-level keys:", list(obj.keys()) if isinstance(obj, dict) else type(obj), flush=True)
sub = obj[key]
out = {}
for k, v in sub.items():
    st = v.storage
    dtype = st.stype if isinstance(st.stype, torch.dtype) else st.stype.dtype
    buf = reader.get_record(f"{prefix}data/{st.skey}")
    flat = torch.frombuffer(bytearray(buf), dtype=dtype)
    assert flat.numel() == st.numel, (k, flat.numel(), st.numel)
    out[k] = flat.as_strided(tuple(v.size), tuple(v.stride), v.offset).clone()
h = hashlib.sha256()
with open(src, "rb") as f:
    for blk in iter(lambda: f.read(1 << 24), b""):
        h.update(blk)
torch.save({key: out, "source": src.split("/")[-1], "source_sha256": h.hexdigest()}, dst)
print("saved", dst, len(out), "tensors", sum(t.numel() for t in out.values()), "params; dtypes",
      sorted({str(t.dtype) for t in out.values()}), "source sha256", h.hexdigest(), flush=True)
