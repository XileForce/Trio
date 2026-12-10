# Phase 1.24 / 2U — Apple validation environment

The run used the isolated research packages on Devin macOS. No personalized artifacts, private timestamps, glucose/insulin records, or production project were inputs.

| Item | Measured inventory |
|---|---|
| OS / architecture | macOS 26.6.2 (25G83), arm64 |
| Virtualization / CPU | `kern.hv_vmm_present=1`; Apple Virtual Machine 1 (VirtualMac2,1), Apple M4 Pro (Virtual), 12 visible cores |
| Memory / storage | 16 GiB RAM; 123 GiB Data volume, 44 GiB available at initial inventory |
| Swift | Apple Swift 6.3.3 (swiftlang-6.3.3.1.3 clang-2100.1.1.101), arm64-apple-macosx26.0 |
| Selected Xcode | Xcode 26.6 (17F113), `/Applications/Xcode.app/Contents/Developer` |
| Alternate Xcode | Xcode 27.0 RC (27A266a), installed but not selected for validation |
| Selected SDKs | macOS 26.5, iOS 26.5, iOS Simulator 26.5 |
| Simulator runtimes | iOS 26.5 (23F73) and iOS 27.0 (24A434); 11 available device entries per runtime. See [simulator inventory](phase124-native-evidence/simulator-devices.json). |
| Test destination | iPhone 17 simulator, iOS 26.5, UDID `EDD9B083-63F1-44E6-9A7B-0A6964CC2561` |
| Python | Homebrew Python 3.12.15, pip 26.2.1; system Python 3.9.6 was not used |
| Core ML | System CoreML.framework at `/System/Library/Frameworks/CoreML.framework`; coremltools 9.0 successfully called `MLModel.predict`. The runtime enumerated CPU and GPU device objects, but no Neural Engine device. This is not evidence of GPU or Neural Engine execution or passthrough. |
| OpenMP | Homebrew libomp 23.1.7 (needed by the LightGBM wheel imported by the export/research modules) |

Inventory commands: `sw_vers`, `uname -m`, `sysctl hw.ncpu hw.memsize kern.hv_vmm_present`, `system_profiler SPHardwareDataType SPDisplaysDataType`, `df -h "$HOME"`, `swift --version`, `xcode-select -p`, `xcodebuild -version`, `xcodebuild -showsdks`, `xcrun simctl list runtimes`, and `xcrun simctl list devices available -j`.

## Isolated dependencies

Use [the resolved macOS requirements](PHASE124_NATIVE_MACOS_REQUIREMENTS.txt), not the Linux export probe lock or the historical Windows research environment. The [Core ML Tools 9.0 release notes](https://github.com/apple/coremltools/releases/tag/9.0) and the repository's `requirements-export.txt` identify PyTorch 2.7.0 as the tested conversion version; the selected exporter uses the TorchScript frontend and the legacy ONNX exporter at opset 18. NumPy 2.2.6, ONNX 1.18.0, and ONNX Runtime 1.22.1 satisfy the research project's declared floors and were verified on this ARM64 Python environment. `pip check` printed `No broken requirements found.` The remaining dependencies are import or test prerequisites, not evidence of research model execution.

From the checkout root, after installing Python 3.12 and libomp (on this machine: `brew install libomp`):

```bash
WORK="$HOME/aegis-native-1.24"
mkdir -p "$WORK"
/opt/homebrew/bin/python3.12 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install -r aegis-observational/docs/PHASE124_NATIVE_MACOS_REQUIREMENTS.txt
"$WORK/venv/bin/python" -m pip check
```

See the [acceptance report](PHASE124_NATIVE_ACCEPTANCE.md) for commands, dispositions and timing evidence.
