import AegisObservationalCore
import AegisObservationalHarness
import SwiftUI

@main
struct AegisSyntheticResearchApp: App {
    private let arguments = ProcessInfo.processInfo.arguments
    private let defaultRun = UUID()

    var body: some Scene {
        WindowGroup {
            let index = arguments.firstIndex(of: "--fixture")
            let fixture = index.flatMap { arguments.dropFirst($0 + 1).first }
                .flatMap(SyntheticResearchScenario.init(rawValue:))
            let run = arguments.firstIndex(of: "--run-id").flatMap { arguments.dropFirst($0 + 1).first }
                .flatMap(UUID.init(uuidString:)) ?? defaultRun
            SyntheticResearchView(
                fixtures: Bundle.main.bundleURL.appendingPathComponent("SyntheticFixtures"),
                root: URL.documentsDirectory.appendingPathComponent(run.uuidString, isDirectory: true),
                initialScenario: fixture,
                benchmark: arguments.contains("--benchmark"),
                diagnostics: arguments.contains("--diagnostics")
            )
        }
    }
}
