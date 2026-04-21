from setuptools import setup
from Cython.Build import cythonize

setup(ext_modules=cythonize(["automata.py", "processing.py", "main.py"], annotate=True))
