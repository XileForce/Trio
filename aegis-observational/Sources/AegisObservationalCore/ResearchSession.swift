import Foundation

public enum ResearchGateError: Error, Equatable, Sendable {
    case researchDisabled
    case notObservational
    case historicalResultsDisabled
    case exportDisabled
    case deleteDisabled
    case resourceSuspended
    case storageFailure
}

public enum SessionIntegrity: Equatable, Sendable {
    case empty
    case ok
    case corrupt
}

/// Pump-disabled research session. Defaults to disabled and refuses ingest,
/// evaluation, export, and deletion until the matching control is enabled.
public final class ResearchSession {
    public private(set) var settings: ResearchSettingsState
    public private(set) var operatingState: ResearchOperatingState
    public private(set) var integrity: SessionIntegrity
    public private(set) var storedRecordCount: FieldPresence<Int>
    public private(set) var lastError: String?
    public private(set) var resourceSamples: [ResourceSample]
    public private(set) var recordsEvictedByRetention: Int
    public private(set) var lastEvaluation: [RetrospectiveEvaluation]?
    public let memoryBudgetBytes: UInt64?

    private let storage: ResearchStorage
    private let monitor: ResourceMonitor
    private let now: () -> Int64
    private var suspendedForResources = false
    private var writeFailed = false

    public init(
        storage: ResearchStorage,
        monitor: ResourceMonitor = ResourceMonitor(),
        memoryBudgetBytes: UInt64? = nil,
        now: @escaping () -> Int64 = { Int64(Date().timeIntervalSince1970) }
    ) {
        self.storage = storage
        self.monitor = monitor
        self.memoryBudgetBytes = memoryBudgetBytes
        self.now = now
        self.settings = .disabledDefault
        self.resourceSamples = []
        self.recordsEvictedByRetention = 0
        self.lastEvaluation = nil
        self.operatingState = .disabled
        self.integrity = .empty
        self.storedRecordCount = .known(0)
        self.lastError = nil
        refreshIntegrity()
        refreshOperatingState()
    }

    public var contextualCollectionAuthorized: Bool {
        settings.researchEnabled && settings.contextualDataConsent
    }

    public func send(_ action: ResearchSettingsAction) {
        settings = ResearchSettingsReducer.reduce(settings, action)
        if !settings.researchEnabled {
            suspendedForResources = false
        }
        refreshOperatingState()
    }

    public func replaceSettings(_ newSettings: ResearchSettingsState) {
        settings = newSettings
        if !settings.researchEnabled {
            suspendedForResources = false
        }
        refreshOperatingState()
    }

    public func sampleResources() -> ResourceSample {
        let sample = monitor.sample(nowUTC: now())
        resourceSamples.append(sample)
        return sample
    }

    @discardableResult
    public func ingest(from provider: ObservationalDataProvider) throws -> ObservationalResearchRecord {
        guard settings.researchEnabled else {
            throw ResearchGateError.researchDisabled
        }
        refreshOperatingState()
        guard operatingState == .observational else {
            throw ResearchGateError.notObservational
        }
        let sample = sampleResources()
        if let budget = memoryBudgetBytes,
           case .known(let bytes) = sample.residentMemoryBytes,
           bytes > budget
        {
            suspendedForResources = true
            lastError = "memory_budget_exceeded"
            refreshOperatingState()
            throw ResearchGateError.resourceSuspended
        }
        let loaded = try provider.loadRecord(nowUTC: now())
        let record = contextualCollectionAuthorized ? loaded : loaded.withholdingWearableContext()
        do {
            let evicted = try storage.append(record, retention: currentRetention())
            recordsEvictedByRetention += evicted
            writeFailed = false
            lastError = nil
            refreshIntegrity()
            refreshOperatingState()
            return record
        } catch let error as ResearchStorageError {
            switch error {
            case .ceilingReached:
                lastError = "retention_ceiling"
                refreshOperatingState()
                throw error
            case .corrupt:
                integrity = .corrupt
                storedRecordCount = .unknown
                lastError = "storage_corrupt"
                refreshOperatingState()
                throw ResearchGateError.storageFailure
            case .writeFailure, .refusedLiveControlLinkage:
                writeFailed = true
                lastError = "storage_write_failed"
                refreshOperatingState()
                throw ResearchGateError.storageFailure
            }
        } catch {
            writeFailed = true
            lastError = "storage_write_failed"
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
    }

    public func evaluate(using model: ResearchModel) throws -> [RetrospectiveEvaluation] {
        guard settings.researchEnabled, settings.historicalResultsVisible else {
            throw ResearchGateError.historicalResultsDisabled
        }
        guard model.provenance.prohibitedForTreatment,
              model.provenance.intendedUse == ResearchSchema.requiredModelUse
        else {
            throw SchemaDecodeError.modelNotPermittedForResearch
        }
        let snapshot: ResearchStoreSnapshot
        do {
            snapshot = try storage.loadSnapshot()
        } catch {
            integrity = .corrupt
            storedRecordCount = .unknown
            lastError = "storage_unreadable"
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
        let evaluations = snapshot.records.map { model.evaluate(record: $0) }
        lastEvaluation = evaluations
        return evaluations
    }

    public func export() throws -> Data {
        guard settings.researchEnabled, settings.exportArmed else {
            throw ResearchGateError.exportDisabled
        }
        do {
            let data = try storage.exportJSON()
            send(.exportConsumed)
            return data
        } catch {
            writeFailed = true
            lastError = "storage_export_failed"
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
    }

    public func deleteResearchData() throws {
        guard settings.researchEnabled, settings.deleteArmed else {
            throw ResearchGateError.deleteDisabled
        }
        do {
            try storage.deleteAll()
            recordsEvictedByRetention = 0
            lastEvaluation = nil
            writeFailed = false
            lastError = nil
            send(.deleteConsumed)
            refreshIntegrity()
        } catch {
            writeFailed = true
            lastError = "storage_delete_failed"
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
    }

    public func presentation(modelProvenance: ModelProvenance?) -> ResearchSettingsViewState {
        ResearchSettingsPresenter.present(
            settings: settings,
            operatingState: operatingState,
            storedRecordCount: storedRecordCount,
            lastEvaluation: lastEvaluation,
            evictedCount: recordsEvictedByRetention,
            lastError: lastError,
            latestResource: resourceSamples.last,
            modelProvenance: modelProvenance
        )
    }

    public static func makePumpDisabledHarness(directoryURL: URL) -> ResearchSession {
        ResearchSession(storage: ResearchStorage(directoryURL: directoryURL))
    }

    private func currentRetention() -> RetentionPolicy {
        RetentionPolicy(
            enabled: settings.retentionEnabled,
            maxRecords: settings.retentionMaxRecords,
            maxAgeSeconds: nil
        )
    }

    private func refreshIntegrity() {
        do {
            let snapshot = try storage.loadSnapshot()
            switch snapshot.integrity {
            case .empty:
                integrity = .empty
                storedRecordCount = .known(0)
            case .ok:
                integrity = .ok
                storedRecordCount = .known(snapshot.records.count)
            case .corrupt:
                integrity = .corrupt
                storedRecordCount = .unknown
            }
        } catch {
            integrity = .corrupt
            storedRecordCount = .unknown
            lastError = "storage_corrupt"
        }
    }

    private func refreshOperatingState() {
        if integrity == .corrupt || writeFailed {
            operatingState = .storageFailure
        } else if suspendedForResources && settings.researchEnabled {
            operatingState = .suspended
        } else if settings.researchEnabled {
            operatingState = .observational
        } else {
            operatingState = .disabled
        }
    }
}
