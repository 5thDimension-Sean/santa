"""Single-thread native reference for differential testing on CPUs."""
import ctypes
import os
import subprocess
from pathlib import Path
import torch

class CPUKernels:
    device = "cpu"

    def __init__(self,witnesses=1):
        if witnesses not in (1,2,3,4):raise ValueError("Choose one to four arithmetic witnesses.")
        self.witnesses=witnesses
        folder = Path(__file__).resolve().parent
        source = folder / "frontier_cpu.cpp"
        lib = source.with_name(source.stem+str(witnesses)).with_suffix(".dll" if os.name=="nt" else ".so")
        latest = max(source.stat().st_mtime,(folder/"frontier_kernel.cu").stat().st_mtime)
        if not lib.exists() or lib.stat().st_mtime < latest:
            subprocess.run(["g++","-std=c++17",f"-DELF_WITNESSES={witnesses}","-O3","-shared","-fPIC",str(source),"-o",str(lib)],check=True)
        self.lib=ctypes.CDLL(str(lib))
        torch.set_num_threads(1)

    @staticmethod
    def sync():
        pass

    def launch(self,name,gx,gy,args):
        fn=getattr(self.lib,"cpu_"+name)
        fn.restype=None
        params=[ctypes.c_void_p(a.data_ptr()) if isinstance(a,torch.Tensor) else a for a in args]
        fn(gx,gy,*params)
