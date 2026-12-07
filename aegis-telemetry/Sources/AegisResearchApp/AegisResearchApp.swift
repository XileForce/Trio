#if canImport(SwiftUI) && os(iOS)
import AegisTelemetryCore
import SwiftUI

@main
public struct AegisResearchApp: App {
    public init() {}

    public var body: some Scene {
        WindowGroup {
            TelemetryDiagnosticsView()
        }
    }
}

public struct TelemetryDiagnosticsView: View {
    @State private var consentGranted = false
    @State private var statusText = "DISABLED"

    public init() {}

    public var body: some View {
        NavigationStack {
            Form {
                Section("Research Telemetry State (Read-Only)") {
                    LabeledContent("State", value: statusText)
                    Toggle("Explicit Observational Consent", isOn: $consentGranted)
                }
                Section("Safety Boundaries") {
                    Text("No live glucose forecasts, alerts, or dosing controls.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Aegis Research")
        }
    }
}
#endif
