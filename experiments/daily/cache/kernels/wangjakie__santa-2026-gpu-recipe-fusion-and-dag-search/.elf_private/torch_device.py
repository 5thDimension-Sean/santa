"""Launch a small NVRTC integer kernel on a PyTorch CUDA stream, without nvcc."""
import ctypes as ct
from pathlib import Path
import os
import torch

class Kernels:
    device = "cuda"
    sync = staticmethod(torch.cuda.synchronize)
    def __init__(self, filename="frontier_kernel.cu", names=("build","match"), witnesses=1):
        if witnesses not in (1,2,3,4):raise ValueError("Choose one to four arithmetic witnesses.")
        self.witnesses=witnesses
        torch.cuda.init()
        torch.empty(1,device="cuda")
        if os.name=="nt":
            lib=Path(torch.__file__).parent/"lib"
            self.directory=os.add_dll_directory(str(lib))
            self.rt=ct.WinDLL(str(next(p for p in lib.glob("nvrtc64*.dll") if "alt" not in p.name)))
            self.driver=ct.WinDLL("nvcuda.dll")
        else:
            from ctypes.util import find_library
            found=find_library("nvrtc")
            if not found:
                import site
                found=next(str(p) for s in site.getsitepackages() for p in Path(s).glob("nvidia/cuda_nvrtc/lib/libnvrtc.so*"))
            self.rt=ct.CDLL(found);self.driver=ct.CDLL("libcuda.so.1")
        def check(status):
            if status:raise RuntimeError(f"CUDA status {status}")
        self.check=check
        program=ct.c_void_p()
        source=Path(__file__).with_name(filename).read_bytes()
        if b'#include "frontier_kernel.cu"' in source:
            source=source.replace(b'#include "frontier_kernel.cu"',Path(__file__).with_name("frontier_kernel.cu").read_bytes())
        check(self.rt.nvrtcCreateProgram(ct.byref(program),source,b"frontier.cu",0,None,None))
        major,minor=torch.cuda.get_device_capability()
        args=(ct.c_char_p*3)(f"--gpu-architecture=compute_{major}{minor}".encode(),b"--std=c++17",
                             f"-DELF_WITNESSES={witnesses}".encode())
        rc=self.rt.nvrtcCompileProgram(program,len(args),args)
        if rc:
            length=ct.c_size_t();self.rt.nvrtcGetProgramLogSize(program,ct.byref(length))
            log=ct.create_string_buffer(length.value);self.rt.nvrtcGetProgramLog(program,log)
            raise RuntimeError(log.value.decode())
        size=ct.c_size_t();check(self.rt.nvrtcGetPTXSize(program,ct.byref(size)))
        ptx=ct.create_string_buffer(size.value);check(self.rt.nvrtcGetPTX(program,ptx))
        check(self.rt.nvrtcDestroyProgram(ct.byref(program)))
        self.module=ct.c_void_p();check(self.driver.cuModuleLoadData(ct.byref(self.module),ptx))
        self.functions={}
        for name in names:
            fun=ct.c_void_p();check(self.driver.cuModuleGetFunction(ct.byref(fun),self.module,name.encode()))
            self.functions[name]=fun
    def launch(self,name,gx,gy,args):
        if not gx or not gy:return
        def arg(x):
            if isinstance(x,torch.Tensor):return ct.c_void_p(x.data_ptr())
            if isinstance(x,ct.c_uint64):return x
            return ct.c_int(x)
        holders=[arg(a) for a in args]
        ptrs=(ct.c_void_p*len(args))(*[ct.addressof(h) for h in holders])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[name],gx,gy,1,128,1,1,0,stream,ptrs,None))
