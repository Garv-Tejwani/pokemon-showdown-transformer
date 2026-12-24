"""Send a batch of numpy arrays to the GPU in as few transfers as possible."""
import numpy as np
import torch


def upload(arrays, device):
    """Send several arrays as one buffer. Integers travel as int32 and floats as float32, bit for bit."""
    parts, at, flat = {}, 0, []
    for name, a in arrays.items():
        kind = torch.float32 if a.dtype.kind == "f" else torch.bool if a.dtype.kind == "b" else torch.long
        if kind is torch.long and a.size and np.abs(a).max() >= 2 ** 31:
            raise ValueError(f"{name} does not fit")
        raw = np.ascontiguousarray(a, dtype=np.float32 if kind is torch.float32 else np.int32).view(np.int32).ravel()
        parts[name] = (at, at + raw.size, a.shape, kind)
        at += raw.size
        flat.append(raw)
    sent = torch.from_numpy(np.concatenate(flat)).to(device)
    return {name: (sent[a:b].view(torch.float32) if kind is torch.float32 else sent[a:b].to(kind)).reshape(shape)
            for name, (a, b, shape, kind) in parts.items()}
