import Foundation

public enum AegisResearchSettingsViewAvailability {
    #if canImport(SwiftUI)
    public static let swiftUILinked = true
    #else
    public static let swiftUILinked = false
    #endif
}

#if canImport(SwiftUI)
import AegisObservationalCore
import SwiftUI

/// Mock Aegis settings for a synthetic, pump-disabled harness.
/// Every control starts disabled. The view does not render live forecasts,
/// alarms, or dosing advice.
public struct AegisResearchSettingsView: View {
    private let session: ResearchSession
    @State private var settings: ResearchSettingsState
    @State private var statusMessage: String

    public init(session: ResearchSession) {
        self.session = session
        _settings = State(initialValue: session.settings)
        _statusMessage = State(initialValue: session.operatingState.rawValue)
    }

    public var body: some View {
        let presentation = ResearchSettingsPresenter.present(
            settings: settings,
            operatingState: session.operatingState,
            storedRecordCount: session.storedRecordCount,
            lastEvaluation: nil,
            evictedCount: session.recordsEvictedByRetention,
            lastError: session.lastError,
            latestResource: nil,
            modelProvenance: nil
        )
        NavigationStack {
            Form {
                Section("Enable Aegis research") {
                    toggle("Enable Aegis research", action: { .setResearchEnabled($0) }, keyPath: \.researchEnabled)
                    Text("Pump attached: \(presentation.pumpAttached ? "yes" : "no"). Treatment control linked: \(presentation.treatmentControlLinked ? "yes" : "no").")
                        .font(.footnote)
                    Text("State: \(statusMessage)")
                        .font(.footnote)
                }
                Section("Optional contextual data consent") {
                    toggle(
                        "Optional contextual data consent",
                        action: { .setContextualDataConsent($0) },
                        keyPath: \.contextualDataConsent
                    )
                    Text("Read-only heart rate, exercise, activity, and sleep. Consent is independent and off by default.")
                        .font(.footnote)
                }
                Section("Historical research results") {
                    toggle(
                        "Historical research results",
                        action: { .setHistoricalResultsVisible($0) },
                        keyPath: \.historicalResultsVisible
                    )
                    Text(historicalCopy(presentation.historicalResults))
                        .font(.footnote)
                }
                Section("Model provenance") {
                    toggle(
                        "Model provenance",
                        action: { .setModelProvenanceVisible($0) },
                        keyPath: \.modelProvenanceVisible
                    )
                    Text("Provenance is shown only after research and this control are both enabled. Intended use is offline observational research.")
                        .font(.footnote)
                }
                Section("Research diagnostics") {
                    toggle(
                        "Research diagnostics",
                        action: { .setDiagnosticsVisible($0) },
                        keyPath: \.diagnosticsVisible
                    )
                    Text("Diagnostics report storage and resource state. They do not emit alarms.")
                        .font(.footnote)
                }
                Section("Data retention") {
                    toggle("Data retention", action: { .setRetentionEnabled($0) }, keyPath: \.retentionEnabled)
                    Text("Retention is off by default. Enabling it bounds only this research store.")
                        .font(.footnote)
                }
                Section("Export") {
                    toggle("Arm export", action: { .setExportArmed($0) }, keyPath: \.exportArmed)
                    Button("Export") {
                        do {
                            _ = try session.export()
                            settings = session.settings
                            statusMessage = "Export completed. No dosing advice included."
                        } catch {
                            statusMessage = "Export disabled."
                        }
                    }
                    .disabled(!presentation.exportControl.actionable)
                }
                Section("Delete research data") {
                    toggle("Arm delete research data", action: { .setDeleteArmed($0) }, keyPath: \.deleteArmed)
                    Button("Delete research data") {
                        do {
                            try session.deleteResearchData()
                            settings = session.settings
                            statusMessage = "Research data deleted."
                        } catch {
                            statusMessage = "Delete disabled."
                        }
                    }
                    .disabled(!presentation.deleteControl.actionable)
                }
            }
            .navigationTitle("Aegis Research")
        }
    }

    private func toggle(
        _ title: String,
        action: @escaping (Bool) -> ResearchSettingsAction,
        keyPath: WritableKeyPath<ResearchSettingsState, Bool>
    ) -> some View {
        Toggle(
            title,
            isOn: Binding(
                get: { settings[keyPath: keyPath] },
                set: { newValue in
                    settings = ResearchSettingsReducer.reduce(settings, action(newValue))
                    session.replaceSettings(settings)
                    statusMessage = session.operatingState.rawValue
                }
            )
        )
    }

    private func historicalCopy(_ results: HistoricalResultsPresentation) -> String {
        switch results {
        case .disabled:
            return "Disabled. No live forecast, alarm, or dosing advice is available."
        case .notYetRun, .available:
            return "Retrospective comparisons of archived observations only. Live forecasts, alarms, and dosing advice are not shown."
        }
    }
}
#endif
