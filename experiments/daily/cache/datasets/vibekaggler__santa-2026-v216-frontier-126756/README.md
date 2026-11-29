# Santa 2026 — v21.6 Hybrid CPU+GPU Frontier (`126,756`)

Self-contained release of our verified **126,756** solution (1,000/1,000 dual-verified) and full C++20 / CUDA `v21.6` solver source code for **Santa 2026 - The Elf Calculator**.

## Contents
- `v21_126756.csv`: Verified 1,000-puzzle submission (`total = 126,756` instructions, `1000/1000 VALID`).
- `v21_triwalk_pro.cpp`: **v21.6 CPU solver** featuring `ksorted ±6` cost-0 anchor windows, non-monotonic overshoot division lift (`V = cur * d <= L`), `SLACK=2` deduplicated reranking, unrestricted Depth-3 MITM (full 43–60 bit range), unary self-op backward edges (`u/2`, `isqrt`), net-register-delta greedy list scheduler, shared-helper destruction + cascading `closure()` multi-consumer repair, Lagrangian Soft-Register Tunneling (`--soft-reg-max 54`), Two-Stage Polish (`96r -> 48r`), and Target-Cone Subtree Grafting.
- `v21_gpu_mitm5.cu`: **v21.6 CUDA GPU solver** featuring Persistent Masked `R1/R2`, High-Cap GPU Basin-Hopping, VRAM shared-hub voting kernel, and GPU overshoot division lift (`V = cur * d <= L`).
- `reg_compiler.cpp`: In-process 48-register physical scheduler / rematerialization compiler (`libreg_compiler.so`, Stage-2.5/4).
- `fast_verify.cpp` & `validator.py`: Independent C++17 (~10 ms) and pure-Python exact integer dual verifiers.
- `puzzle_meta.csv`: Puzzle family, tier, target count, and bit-width metadata.

## Quick Build (Linux / Kaggle VM)
```bash
mkdir -p build
g++ -std=c++17 -O3 -Wall -Wextra fast_verify.cpp -o build/fast_verify
g++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC reg_compiler.cpp -o build/libreg_compiler.so
g++ -O3 -march=native -std=c++20 -fopenmp v21_triwalk_pro.cpp -Lbuild -lreg_compiler -Wl,-rpath,'$ORIGIN' -o build/v21_triwalk_pro
nvcc -O3 -arch=sm_75 -std=c++17 v21_gpu_mitm5.cu -ldl -o build/v21_gpu_mitm5
```
