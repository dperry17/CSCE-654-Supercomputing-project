
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent

setup(
    name="tilespgemm_cuda",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="tilespgemm_cuda",
            sources=[
                str(ROOT / "spgemm_wrapper.cc"),
                str(ROOT / "spgemm.cu"),
            ],
            extra_compile_args={
                "cxx": [
                    "-O3",
                    "-std=c++20",
                ],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "-lineinfo",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",

                    # RTX 3050 Laptop GPU: Ampere, SM 8.6
                    "-gencode=arch=compute_86,code=sm_86",
                    "-gencode=arch=compute_86,code=compute_86",
                ],
            },
        )
    ],
    cmdclass={
        "build_ext": BuildExtension.with_options(
            use_ninja=True,
        )
    },
)
