# Browser distribution notices

The browser bundle includes ONNX Runtime Web 1.31.1, Pyodide 0.27.7, and Verovio 6.4.1. The browser build includes this directory and the local defusedxml package license.

- The ONNX Runtime MIT license and third-party notices are the files from Microsoft's [ONNX Runtime 1.31.1 distribution](https://pypi.org/project/onnxruntime/1.31.1/#files). The browser uses the corresponding [ONNX Runtime Web 1.31.1 npm package](https://www.npmjs.com/package/onnxruntime-web/v/1.31.1).
- Pyodide distributes its own license and a CPython 3.12.7 runtime. [Pyodide license](https://github.com/pyodide/pyodide/blob/0.27.7/LICENSE) · [CPython license](https://github.com/python/cpython/blob/v3.12.7/LICENSE)
- Verovio publishes COPYING and COPYING.LESSER with its corresponding source. [Verovio 6.4.1 source and terms](https://github.com/rism-digital/verovio/tree/version-6.4.1)

The build also copies the license and notice files supplied with the installed npm runtime dependencies.
