"""Fused CUDA objective for the auxiliary H candidate."""

from torch.nn import functional as F
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch
import os
from ctypes.util import find_library


@lru_cache(None)
def kernel():
    torch.cuda.init()
    torch.empty(1, device="cuda")
    lib = Path(torch.__file__).parent / "lib"
    if os.name == "nt":
        nv = ct.WinDLL(str(next(lib.glob("nvrtc64_*_0.dll"))))
        drv = ct.WinDLL("nvcuda.dll")
    else:
        # Use the CUDA runtime from the environment or system toolkit.
        parent = Path(torch.__file__).resolve().parent.parent
        names = list(parent.glob("nvidia/*/lib/libnvrtc.so*"))
        nv = ct.CDLL(str(names[0]) if names else find_library("nvrtc") or "libnvrtc.so")
        drv = ct.CDLL("libcuda.so.1")

    def ok(code):
        if code:
            raise RuntimeError("CUDA return code " + str(code))

    prog = ct.c_void_p()
    code = Path(__file__).with_name("switch_fast.cu").read_bytes()
    ok(nv.nvrtcCreateProgram(ct.byref(prog), code, b"solve.cu", 0, None, None))
    sm = "".join(map(str, torch.cuda.get_device_capability()))
    opts = (ct.c_char_p * 1)(("--gpu-architecture=compute_" + sm).encode())
    if nv.nvrtcCompileProgram(prog, 1, opts):
        n = ct.c_size_t()
        nv.nvrtcGetProgramLogSize(prog, ct.byref(n))
        log = ct.create_string_buffer(n.value)
        nv.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value)
    size = ct.c_size_t()
    ok(nv.nvrtcGetPTXSize(prog, ct.byref(size)))
    ptx = ct.create_string_buffer(size.value)
    ok(nv.nvrtcGetPTX(prog, ptx))
    ok(nv.nvrtcDestroyProgram(ct.byref(prog)))
    mod = ct.c_void_p()
    fn = ct.c_void_p()
    ok(drv.cuModuleLoadData(ct.byref(mod), ptx))
    ok(drv.cuModuleGetFunction(ct.byref(fn), mod, b"solve"))

    def launch(z, t, w):
        args = [ct.c_void_p(x.data_ptr()) for x in (z, t, w)] + [ct.c_int(z.size(3))]
        params = (ct.c_void_p * 4)(*[ct.addressof(x) for x in args])
        ok(
            drv.cuLaunchKernel(
                fn,
                4,
                1,
                1,
                336,
                1,
                1,
                0,
                ct.c_void_p(torch.cuda.current_stream().cuda_stream),
                params,
                None,
            )
        )

    return launch


def fast(z):
    assert z.shape[:3] == (48, 7, 4) and z.is_cuda and z.dtype == torch.float32
    z = z.contiguous()
    w = torch.empty_like(z)
    t = z.new_empty(8)
    kernel()(z, t, w)
    shift = (z * w).sum((0, 1, 3))
    return t[:4] + (shift - shift.detach()), t[4:]


def compute(raw, e, method):
    assert method == "H"
    w = F.softplus(raw.double()) + 0.0001
    l, r = w[:, 0, None], w[:, 1, None]
    width = w.sum(1).mean((0, 2))
    err = e.double()
    base = 0.025 * width.mean() + 0.5 * (F.relu(-err - l) + F.relu(err - r)).mean()
    z = torch.maximum(-err / l, err / r).clamp_min(1e-7).log().float()
    a, it = fast(z)
    direct = 0.025 * (width * a.double().exp()).mean()
    return base + 0.75 * (direct - base), a, it, z
