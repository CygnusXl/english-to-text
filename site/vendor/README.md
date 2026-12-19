# Third-party files (copied unchanged from npm, served from this site so no outside service is used)

| File | Package | Version | License |
|---|---|---|---|
| `opencv.js` | `@techstark/opencv-js` (OpenCV compiled to WebAssembly) | 5.0.0-release.1 | Apache-2.0 |
| `ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs`, `ort-wasm-simd-threaded.wasm` | `onnxruntime-web` (`dist/`) | 1.31.1 | MIT |
| `../coi-serviceworker.min.js` | `coi-serviceworker` | 0.1.7 | MIT |
| `../data/frequency_dictionary_en_82_765.txt` | `symspellpy` (SymSpell word list) | - | MIT |

`coi-serviceworker` lets GitHub Pages (which cannot set response headers) use several CPU threads in
the browser. The first visit reloads the page once; if it is blocked the site still works, just slower.
