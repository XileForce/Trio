import Foundation

public struct ResearchSettingsState: Codable, Equatable, Sendable {
    public var researchEnabled: Bool
    public var contextualDataConsent: Bool
    public var historicalResultsVisible: Bool
    public var modelProvenanceVisible: Bool
    public var diagnosticsVisible: Bool
    public var retentionEnabled: Bool
    public var retentionMaxRecords: Int
    public var exportArmed: Bool
    public var deleteArmed: Bool

    public init(
        researchEnabled: Bool = false,
        contextualDataConsent: Bool = false,
        historicalResultsVisible: Bool = false,
        modelProvenanceVisible: Bool = false,
        diagnosticsVisible: Bool = false,
        retentionEnabled: Bool = false,
        retentionMaxRecords: Int = 500,
        exportArmed: Bool = false,
        deleteArmed: Bool = false
    ) {
        self.researchEnabled = researchEnabled
        self.contextualDataConsent = contextualDataConsent
        self.historicalResultsVisible = historicalResultsVisible
        self.modelProvenanceVisible = modelProvenanceVisible
        self.diagnosticsVisible = diagnosticsVisible
        self.retentionEnabled = retentionEnabled
        self.retentionMaxRecords = retentionMaxRecords
        self.exportArmed = exportArmed
        self.deleteArmed = deleteArmed
    }

    public static let disabledDefault = ResearchSettingsState()
}

public enum ResearchSettingsAction: Equatable, Sendable {
    case setResearchEnabled(Bool)
    case setContextualDataConsent(Bool)
    case setHistoricalResultsVisible(Bool)
    case setModelProvenanceVisible(Bool)
    case setDiagnosticsVisible(Bool)
    case setRetentionEnabled(Bool)
    case setExportArmed(Bool)
    case setDeleteArmed(Bool)
    case exportConsumed
    case deleteConsumed
}

public enum ResearchSettingsReducer {
    public static func reduce(
        _ state: ResearchSettingsState,
        _ action: ResearchSettingsAction
    ) -> ResearchSettingsState {
        var next = state
        switch action {
        case .setResearchEnabled(let enabled):
            next.researchEnabled = enabled
            if !enabled {
                next.contextualDataConsent = false
                next.historicalResultsVisible = false
                next.modelProvenanceVisible = false
                next.diagnosticsVisible = false
                next.retentionEnabled = false
                next.exportArmed = false
                next.deleteArmed = false
            }
        case .setContextualDataConsent(let granted):
            guard next.researchEnabled else {
                next.contextualDataConsent = false
                return next
            }
            next.contextualDataConsent = granted
        case .setHistoricalResultsVisible(let visible):
            guard next.researchEnabled else {
                next.historicalResultsVisible = false
                return next
            }
            next.historicalResultsVisible = visible
        case .setModelProvenanceVisible(let visible):
            guard next.researchEnabled else {
                next.modelProvenanceVisible = false
                return next
            }
            next.modelProvenanceVisible = visible
        case .setDiagnosticsVisible(let visible):
            guard next.researchEnabled else {
                next.diagnosticsVisible = false
                return next
            }
            next.diagnosticsVisible = visible
        case .setRetentionEnabled(let enabled):
            guard next.researchEnabled else {
                next.retentionEnabled = false
                return next
            }
            next.retentionEnabled = enabled
            if enabled, next.retentionMaxRecords < 1 {
                next.retentionMaxRecords = 1
            }
        case .setExportArmed(let armed):
            guard next.researchEnabled else {
                next.exportArmed = false
                return next
            }
            next.exportArmed = armed
        case .setDeleteArmed(let armed):
            guard next.researchEnabled else {
                next.deleteArmed = false
                return next
            }
            next.deleteArmed = armed
        case .exportConsumed:
            next.exportArmed = false
        case .deleteConsumed:
            next.deleteArmed = false
            next.exportArmed = false
        }
        return next
    }
}

public enum ResearchOperatingState: String, Codable, Equatable, Sendable {
    case disabled = "DISABLED"
    case observational = "OBSERVATIONAL"
    case suspended = "SUSPENDED"
    case storageFailure = "STORAGE_FAILURE"
}

public enum HistoricalResultsPresentation: Equatable, Sendable {
    case disabled
    case notYetRun
    case available(compared: Int, abstainedRecords: Int)
}

public enum ModelProvenancePresentation: Equatable, Sendable {
    case disabled
    case visible(modelID: String, modelVersion: String, prohibitedForTreatment: Bool)
}

public struct DiagnosticsPresentation: Equatable, Sendable {
    public let visible: Bool
    public let storedRecordCount: FieldPresence<Int>
    public let lastError: String?
    public let latestResource: ResourceSample?
}

public struct RetentionPresentation: Equatable, Sendable {
    public let enabled: Bool
    public let maxRecords: Int
    public let evictedCount: Int
}

public struct ActionControlPresentation: Equatable, Sendable {
    public let armed: Bool
    public let actionable: Bool
}

public struct ResearchSettingsViewState: Equatable, Sendable {
    public let operatingState: ResearchOperatingState
    public let researchEnabled: Bool
    public let contextualDataConsent: Bool
    public let contextualCollectionAuthorized: Bool
    public let historicalResults: HistoricalResultsPresentation
    public let modelProvenance: ModelProvenancePresentation
    public let diagnostics: DiagnosticsPresentation
    public let retention: RetentionPresentation
    public let exportControl: ActionControlPresentation
    public let deleteControl: ActionControlPresentation
    public let exposesLiveForecast: Bool
    public let exposesAlarm: Bool
    public let exposesDosingAdvice: Bool
    public let exposesWidgets: Bool
    public let exposesLiveActivities: Bool
    public let pumpAttached: Bool
    public let treatmentControlLinked: Bool
    public let wearableContextSummary: String
    public let privacySummary: String
    public let historicalComparisonSummary: String
    public let modelPerformanceSummary: String
    public let fifthMainDashboardCurve: String
    public let configuresMLHyperparameters: Bool
}

public enum ResearchSettingsPresenter {
    public static func present(
        settings: ResearchSettingsState,
        operatingState: ResearchOperatingState,
        storedRecordCount: FieldPresence<Int>,
        lastEvaluation: [RetrospectiveEvaluation]?,
        evictedCount: Int,
        lastError: String?,
        latestResource: ResourceSample?,
        modelProvenance: ModelProvenance?
    ) -> ResearchSettingsViewState {
        let historical: HistoricalResultsPresentation
        if !settings.researchEnabled || !settings.historicalResultsVisible {
            historical = .disabled
        } else if let lastEvaluation {
            let compared = lastEvaluation.reduce(0) { partial, item in
                partial + item.horizonComparisons.filter { $0.outcome == "compared" }.count
            }
            let abstainedRecords = lastEvaluation.filter(\.abstained).count
            historical = .available(compared: compared, abstainedRecords: abstainedRecords)
        } else {
            historical = .notYetRun
        }

        let provenance: ModelProvenancePresentation
        if settings.researchEnabled, settings.modelProvenanceVisible, let modelProvenance {
            provenance = .visible(
                modelID: modelProvenance.modelID,
                modelVersion: modelProvenance.modelVersion,
                prohibitedForTreatment: modelProvenance.prohibitedForTreatment
            )
        } else {
            provenance = .disabled
        }

        return ResearchSettingsViewState(
            operatingState: operatingState,
            researchEnabled: settings.researchEnabled,
            contextualDataConsent: settings.contextualDataConsent,
            contextualCollectionAuthorized: settings.researchEnabled && settings.contextualDataConsent,
            historicalResults: historical,
            modelProvenance: provenance,
            diagnostics: DiagnosticsPresentation(
                visible: settings.researchEnabled && settings.diagnosticsVisible,
                storedRecordCount: storedRecordCount,
                lastError: settings.researchEnabled && settings.diagnosticsVisible ? lastError : nil,
                latestResource: settings.researchEnabled && settings.diagnosticsVisible ? latestResource : nil
            ),
            retention: RetentionPresentation(
                enabled: settings.researchEnabled && settings.retentionEnabled,
                maxRecords: settings.retentionMaxRecords,
                evictedCount: evictedCount
            ),
            exportControl: ActionControlPresentation(
                armed: settings.exportArmed,
                actionable: settings.researchEnabled && settings.exportArmed
            ),
            deleteControl: ActionControlPresentation(
                armed: settings.deleteArmed,
                actionable: settings.researchEnabled && settings.deleteArmed
            ),
            exposesLiveForecast: false,
            exposesAlarm: false,
            exposesDosingAdvice: false,
            exposesWidgets: false,
            exposesLiveActivities: false,
            pumpAttached: false,
            treatmentControlLinked: false,
            wearableContextSummary: settings.researchEnabled && settings.contextualDataConsent
                ? "Optional wearable context is consented. It is not a glucose source."
                : "Optional wearable context is off.",
            privacySummary: "Research records stay in the caller-supplied directory. This module does not upload them.",
            historicalComparisonSummary: settings.researchEnabled && settings.historicalResultsVisible
                ? "Historical comparisons use archived curves and matured outcomes. Live overlays are not shown."
                : "Historical comparisons are off.",
            modelPerformanceSummary: settings.researchEnabled && settings.historicalResultsVisible
                ? "Model performance is a retrospective table. No hyperparameters are edited here."
                : "Model performance is off.",
            fifthMainDashboardCurve: DeferredFifthCurve.status,
            configuresMLHyperparameters: false
        )
    }
}
