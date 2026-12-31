# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""HIP Python's stand-in for the ``cuda.bindings`` package of cuda-python.

The interop layer aims at API compatibility with the ``cuda.bindings``
package of CUDA 13 cuda-python. This module provides the package-level
attributes that consumers check, such as ``__version__``.

``cuda/`` has no ``__init__.py`` so that other ``cuda.*`` distributions can
be installed next to this one.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

#: The cuda-python ``cuda.bindings`` version whose API this layer targets.
__version__ = "13.0.0"

#: The version of the installed ``hip-python-interop`` wheel.
try:
    __hip_python_version__ = _version("hip-python-interop")
except PackageNotFoundError:  # imported from a source tree, not installed
    __hip_python_version__ = None

#: Marks the module as provided by HIP Python, like the generated submodules.
HIP_PYTHON = True

__all__ = ["HIP_PYTHON", "__hip_python_version__", "__version__"]
