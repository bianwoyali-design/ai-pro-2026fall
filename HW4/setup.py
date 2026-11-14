import os
from glob import glob

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    ext_modules=[
        CUDAExtension(
            name="mytensor._C",
            sources=glob("csrc/**/*.cpp", recursive=True)
            + glob("csrc/**/*.cu", recursive=True),
            include_dirs=[os.path.abspath("csrc")],
            libraries=["cublas"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
