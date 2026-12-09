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

/// Retrospective Aegis settings for a synthetic, pump-disabled harness.
/// Every control starts disabled. The view does not render live forecasts,
/// alarms, widgets, Live Activities, dosing advice, or model hyperparameters.
@MainActor
public struct AegisResearchSettingsView: View {
    private let session: ResearchSession
    private let chart: ForecastComparisonChartModel?
    private let dashboard: HistoricalPerformanceDashboard?
    @State private var settings: ResearchSettingsState
    @State private var viewState: ResearchSettingsViewState
    @State private var statusMessage: String
    /// Increments on every local edit so an older settings task cannot publish over a newer one.
    @State private var settingsGeneration = 0

    public init(
        session: ResearchSession,
        chart: ForecastComparisonChartModel? = nil,
        dashboard: HistoricalPerformanceDashboard? = nil
    ) {
        self.session = session
        self.chart = chart
        self.dashboard = dashboard
        let initial = ResearchSettingsPresenter.present(
            settings: .disabledDefault,
            operatingState: .disabled,
            storedRecordCount: .unknown,
            lastEvaluation: nil,
            evictedCount: 0,
            lastError: nil,
            latestResource: nil,
            modelProvenance: nil
        )
        _settings = State(initialValue: .disabledDefault)
        _viewState = State(initialValue: initial)
        _statusMessage = State(initialValue: initial.operatingState.rawValue)
    }

    public var body: some View {
        NavigationStack {
            Form {
                Section("Enable Aegis research") {
                    toggle("Enable Aegis research", action: { .setResearchEnabled($0) }, keyPath: \.researchEnabled)
                    Text("Off by default.")
                        .font(.footnote)
                }
                Section("Status") {
                    Text("State: \(statusMessage)")
                    Text("Pump attached: \(viewState.pumpAttached ? "yes" : "no"). Treatment control linked: \(viewState.treatmentControlLinked ? "yes" : "no").")
                        .font(.footnote)
                    Text(DeferredFifthCurve.notice)
                        .font(.footnote)
                }
                Section("Historical comparisons") {
                    toggle(
                        "Historical comparisons",
                        action: { .setHistoricalResultsVisible($0) },
                        keyPath: \.historicalResultsVisible
                    )
                    Text(viewState.historicalComparisonSummary)
                        .font(.footnote)
                    if let chart {
                        ForecastComparisonChartView(model: chart)
                    } else {
                        Text("No archived comparison is loaded.")
                            .font(.footnote)
                    }
                }
                Section("Model performance") {
                    Text(viewState.modelPerformanceSummary)
                        .font(.footnote)
                    if let dashboard {
                        HistoricalPerformanceDashboardView(model: dashboard)
                    }
                    Text("No model hyperparameters are configured here.")
                        .font(.footnote)
                }
                Section("Model provenance") {
                    toggle(
                        "Model provenance",
                        action: { .setModelProvenanceVisible($0) },
                        keyPath: \.modelProvenanceVisible
                    )
                    Text("Provenance is shown only after research and this control are both enabled.")
                        .font(.footnote)
                }
                Section("Optional wearable context") {
                    toggle(
                        "Optional wearable context",
                        action: { .setContextualDataConsent($0) },
                        keyPath: \.contextualDataConsent
                    )
                    Text(viewState.wearableContextSummary)
                        .font(.footnote)
                }
                Section("Diagnostics") {
                    toggle(
                        "Research diagnostics",
                        action: { .setDiagnosticsVisible($0) },
                        keyPath: \.diagnosticsVisible
                    )
                    Text("Diagnostics report storage and resource state. They do not emit alarms.")
                        .font(.footnote)
                }
                Section("Data and privacy") {
                    Text(viewState.privacySummary)
                        .font(.footnote)
                }
                Section("Retention") {
                    toggle("Data retention", action: { .setRetentionEnabled($0) }, keyPath: \.retentionEnabled)
                    Text("Retention is off by default. Hard record and byte ceilings still apply.")
                        .font(.footnote)
                }
                Section("Export") {
                    toggle("Arm export", action: { .setExportArmed($0) }, keyPath: \.exportArmed)
                    Button("Export") {
                        Task { await export() }
                    }
                    .disabled(!viewState.exportControl.actionable)
                }
                Section("Delete research data") {
                    toggle("Arm delete research data", action: { .setDeleteArmed($0) }, keyPath: \.deleteArmed)
                    Button("Delete existing research data") {
                        Task { await deleteExisting() }
                    }
                    .disabled(viewState.researchEnabled && !viewState.deleteControl.actionable)
                    Text("Deleting research data does not change insulin delivery.")
                        .font(.footnote)
                }
            }
            .navigationTitle("Aegis Research")
        }
        .task { await reload() }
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
                    settingsGeneration += 1
                    let generation = settingsGeneration
                    let snapshot = settings
                    Task {
                        await session.replaceSettings(snapshot)
                        guard generation == settingsGeneration else { return }
                        await reload()
                    }
                }
            )
        )
    }

    private func reload() async {
        let generation = settingsGeneration
        let presentation = await session.presentation(modelProvenance: nil)
        guard generation == settingsGeneration else { return }
        let currentSettings = await session.settings
        guard generation == settingsGeneration else { return }
        viewState = presentation
        settings = currentSettings
        statusMessage = presentation.operatingState.rawValue
    }

    private func export() async {
        do {
            _ = try await session.export()
            await reload()
            statusMessage = "Export completed. No dosing advice included."
        } catch {
            statusMessage = "Export disabled."
        }
    }

    private func deleteExisting() async {
        do {
            if settings.researchEnabled {
                try await session.deleteResearchData()
            } else {
                let request = try ExplicitResearchDeletion(phrase: ExplicitResearchDeletion.requiredPhrase)
                try await session.deleteExistingResearchData(request)
            }
            await reload()
            statusMessage = "Research data deleted."
        } catch {
            statusMessage = "Delete disabled."
        }
    }
}
#endif
