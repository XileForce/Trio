#if !os(macOS)
#error("AegisOfflineParityCLI is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import AegisOfflineParityCore
import Foundation

@main
struct AegisOfflineParityCLI {
    static func main() throws {
        let args = CommandLine.arguments
        if let idx = args.firstIndex(of: "--verify"), idx + 1 < args.count {
            let url = URL(fileURLWithPath: args[idx + 1])
            let data = try Data(contentsOf: url)
            let request = try JSONDecoder().decode(ParityRequest.self, from: data)
            let result = OfflineParityEngine.evaluate(request)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
            let out = try encoder.encode(result)
            print(String(decoding: out, as: UTF8.self))
            if result.status != .numericalParityPass {
                Foundation.exit(1)
            }
            return
        }
        print("Usage: aegis-offline-parity --verify <request.json>")
        Foundation.exit(2)
    }
}
