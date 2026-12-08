import Foundation

public enum ResearchGateError: Error, Equatable, Sendable {
    case researchDisabled
    case notObservational
    case historicalResultsDisabled
    case exportDisabled
    case deleteDisabled
    case resourceSuspended
    case storageFailure
    case cancelled
}

public enum SessionIntegrity: Equatable, Sendable {
    case notInspected
    case empty
    case ok
    case corrupt
}

public struct ExplicitResearchDeletion: Equatable, Sendable {
    public static let requiredPhrase = "delete-existing-research-data"
    public let phrase: String

    public init(phrase: String) throws {
        guard phrase == Self.requiredPhrase else {
            throw ResearchGateError.deleteDisabled
        }
        self.phrase = phrase
    }
}

/// Pump-disabled research session. Construction does not read storage, load a
/// model, sample resources, or schedule work. Those begin only after research
/// is enabled, except for an explicit deletion request which may run while disabled.
public actor ResearchSession {
    public private(set) var settings: ResearchSettingsState
    public private(set) var operatingState: ResearchOperatingState
    public private(set) var integrity: SessionIntegrity
    public private(set) var storedRecordCount: FieldPresence<Int>
    public private(set) var lastError: String?
    public private(set) var recordsEvictedByRetention: Int
    public private(set) var lastEvaluation: [RetrospectiveEvaluation]?
    public private(set) var evaluationAggregate = StreamingEvaluationAggregate()
    public private(set) var modelLoadCount = 0
    public private(set) var modelInitAttemptCount = 0
    public private(set) var modelInitFailureCount = 0
    public private(set) var acceptedIngestCount = 0
    public let healthKitAuthorizationCount = 0
    public let backgroundTaskCount = 0
    public let pollingCycleCount = 0
    public let scheduledOperationCount = 0
    public let networkSyncCount = 0
    public let memoryBudgetBytes: UInt64?
    public let diagnosticCapacity: Int

    private let storage: ResearchStorage
    private let monitor: ResourceMonitor
    private let now: @Sendable () -> Int64
    private let gate = ActivityGate()
    private var suspendedForResources = false
    private var writeFailed = false
    private var resourceRing: DiagnosticRing<ResourceSample>
    private var diagnosticRing: DiagnosticRing<String>
    private var beforeStoreHook: (@Sendable () async -> Void)?
    private var beforeEvaluationHook: (@Sendable (Int) async -> Void)?
    private var beforeExportHook: (@Sendable () async -> Void)?
    private var beforeResourceCommitHook: (@Sendable () async -> Void)?

    public init(
        storage: ResearchStorage,
        monitor: ResourceMonitor = ResourceMonitor(),
        memoryBudgetBytes: UInt64? = nil,
        diagnosticCapacity: Int = 32,
        now: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970) }
    ) {
        self.storage = storage
        self.monitor = monitor
        self.memoryBudgetBytes = memoryBudgetBytes
        self.diagnosticCapacity = max(diagnosticCapacity, 1)
        self.now = now
        self.settings = .disabledDefault
        self.recordsEvictedByRetention = 0
        self.lastEvaluation = nil
        self.operatingState = .disabled
        self.integrity = .notInspected
        self.storedRecordCount = .unknown
        self.lastError = nil
        self.resourceRing = DiagnosticRing(capacity: max(diagnosticCapacity, 1))
        self.diagnosticRing = DiagnosticRing(capacity: max(diagnosticCapacity, 1))
    }

    public var resourceSamples: [ResourceSample] { resourceRing.contents }
    public var diagnosticEvents: [String] { diagnosticRing.contents }

    public var contextualCollectionAuthorized: Bool {
        settings.researchEnabled && settings.contextualDataConsent
    }

    public func setBeforeStoreHook(_ hook: (@Sendable () async -> Void)?) {
        beforeStoreHook = hook
    }

    public func setBeforeEvaluationHook(_ hook: (@Sendable (Int) async -> Void)?) {
        beforeEvaluationHook = hook
    }

    public func setBeforeExportHook(_ hook: (@Sendable () async -> Void)?) {
        beforeExportHook = hook
    }

    public func setBeforeResourceCommitHook(_ hook: (@Sendable () async -> Void)?) {
        beforeResourceCommitHook = hook
    }

    public func resetSession() {
        gate.invalidate()
        lastEvaluation = nil
        evaluationAggregate = StreamingEvaluationAggregate()
        suspendedForResources = false
        note("session_reset")
        refreshOperatingState()
    }

    public func currentEpoch() -> UInt64 {
        gate.currentEpoch()
    }

    public func send(_ action: ResearchSettingsAction) async {
        let wasEnabled = settings.researchEnabled
        settings = ResearchSettingsReducer.reduce(settings, action)
        if wasEnabled && !settings.researchEnabled {
            suspendedForResources = false
            writeFailed = false
            note("research_disabled")
        }
        syncGate()
        if settings.researchEnabled && !wasEnabled {
            await inspectStorage()
        }
        refreshOperatingState()
    }

    public func replaceSettings(_ newSettings: ResearchSettingsState) async {
        let wasEnabled = settings.researchEnabled
        settings = newSettings
        if wasEnabled && !settings.researchEnabled {
            suspendedForResources = false
            writeFailed = false
            note("research_disabled")
        }
        syncGate()
        if settings.researchEnabled && !wasEnabled {
            await inspectStorage()
        }
        refreshOperatingState()
    }

    public func sampleResources() async throws -> ResourceSample {
        guard settings.researchEnabled else {
            throw ResearchGateError.researchDisabled
        }
        let token = gate.currentEpoch()
        guard gate.isCurrent(token) else { throw ResearchGateError.cancelled }
        let sample = await monitor.sample(nowUTC: now())
        let hook = beforeResourceCommitHook
        beforeResourceCommitHook = nil
        if let hook {
            await hook()
        }
        guard gate.isCurrent(token), settings.researchEnabled else {
            throw ResearchGateError.cancelled
        }
        resourceRing.append(sample)
        return sample
    }

    @discardableResult
    public func ingest(from provider: ObservationalDataProvider) async throws -> ObservationalResearchRecord {
        guard settings.researchEnabled else {
            throw ResearchGateError.researchDisabled
        }
        let token = gate.currentEpoch()
        guard gate.isCurrent(token) else { throw ResearchGateError.cancelled }
        try Task.checkCancellation()
        refreshOperatingState()
        guard operatingState == .observational else {
            if operatingState == .suspended { throw ResearchGateError.resourceSuspended }
            throw ResearchGateError.notObservational
        }
        let sample = try await sampleResources()
        guard gate.isCurrent(token), settings.researchEnabled else { throw ResearchGateError.cancelled }
        if suspends(for: sample) {
            suspendedForResources = true
            lastError = "memory_budget_exceeded"
            note("resource_suspended")
            refreshOperatingState()
            throw ResearchGateError.resourceSuspended
        }
        let loaded = try provider.loadRecord(nowUTC: now())
        let hook = beforeStoreHook
        beforeStoreHook = nil
        if let hook {
            await hook()
        }
        try Task.checkCancellation()
        guard gate.isCurrent(token), settings.researchEnabled else {
            throw ResearchGateError.cancelled
        }
        let record = contextualCollectionAuthorized ? loaded : loaded.withholdingWearableContext()
        do {
            let evicted = try await storage.append(
                record,
                retention: currentRetention(),
                permit: gate,
                permitToken: token
            )
            guard gate.isCurrent(token), settings.researchEnabled else {
                throw ResearchGateError.cancelled
            }
            recordsEvictedByRetention += evicted
            acceptedIngestCount += 1
            writeFailed = false
            lastError = nil
            await refreshCountFromCache()
            refreshOperatingState()
            return record
        } catch let error as ResearchStorageError {
            switch error {
            case .notPermitted:
                throw ResearchGateError.cancelled
            case .ceilingReached, .byteCeilingReached:
                lastError = "retention_ceiling"
                note("retention_ceiling")
                refreshOperatingState()
                throw error
            case .corrupt:
                integrity = .corrupt
                storedRecordCount = .unknown
                lastError = "storage_corrupt"
                note("storage_corrupt")
                refreshOperatingState()
                throw ResearchGateError.storageFailure
            case .writeFailure, .refusedLiveControlLinkage:
                writeFailed = true
                lastError = "storage_write_failed"
                note("storage_write_failed")
                refreshOperatingState()
                throw ResearchGateError.storageFailure
            }
        } catch let error as ResearchGateError {
            throw error
        } catch {
            writeFailed = true
            lastError = "storage_write_failed"
            note("storage_write_failed")
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
    }

    public func evaluate(using model: any ResearchModel) async throws -> [RetrospectiveEvaluation] {
        guard settings.researchEnabled, settings.historicalResultsVisible else {
            throw ResearchGateError.historicalResultsDisabled
        }
        guard model.provenance.prohibitedForTreatment,
              model.provenance.intendedUse == ResearchSchema.requiredModelUse
        else {
            throw SchemaDecodeError.modelNotPermittedForResearch
        }
        let token = gate.currentEpoch()
        guard gate.isCurrent(token) else { throw ResearchGateError.cancelled }
        let locators: [RecordLocator]
        do {
            locators = try await storage.locators(archivedFrom: .min, archivedThrough: .max)
        } catch {
            integrity = .corrupt
            storedRecordCount = .unknown
            lastError = "storage_unreadable"
            note("storage_unreadable")
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
        let evaluationHook = beforeEvaluationHook
        beforeEvaluationHook = nil
        var evaluations: [RetrospectiveEvaluation] = []
        var aggregate = StreamingEvaluationAggregate()
        for (index, locator) in locators.enumerated() {
            try Task.checkCancellation()
            guard gate.isCurrent(token), settings.researchEnabled else {
                throw ResearchGateError.cancelled
            }
            if let evaluationHook {
                await evaluationHook(index)
            }
            guard gate.isCurrent(token), settings.researchEnabled, settings.historicalResultsVisible else {
                throw ResearchGateError.cancelled
            }
            let record: ObservationalResearchRecord
            do {
                record = try await storage.loadRecord(sequence: locator.sequence)
            } catch {
                integrity = .corrupt
                storedRecordCount = .unknown
                lastError = "storage_unreadable"
                refreshOperatingState()
                throw ResearchGateError.storageFailure
            }
            let evaluation = model.evaluate(record: record)
            let retained = evaluations.count < ResearchResourceLimits.maxRetainedEvaluations
            if retained {
                evaluations.append(evaluation)
            }
            aggregate.absorb(evaluation, retained: retained)
            if (index + 1) % ResearchResourceLimits.maxRecordsPerEvaluationBatch == 0 {
                guard gate.isCurrent(token), settings.researchEnabled, settings.historicalResultsVisible else {
                    throw ResearchGateError.cancelled
                }
            }
        }
        guard gate.isCurrent(token), settings.researchEnabled, settings.historicalResultsVisible else {
            throw ResearchGateError.cancelled
        }
        lastEvaluation = evaluations
        evaluationAggregate = aggregate
        return evaluations
    }

    /// Publishes a result only when `epoch` is still the active research epoch.
    /// A stale callback returns false and leaves the session disabled if research is off.
    @discardableResult
    public func publishIfCurrent(epoch: UInt64, evaluation: [RetrospectiveEvaluation]) -> Bool {
        guard gate.isCurrent(epoch), settings.researchEnabled, settings.historicalResultsVisible else {
            note("stale_callback_dropped")
            return false
        }
        lastEvaluation = evaluation
        return true
    }

    public func loadLightweightModel(from data: Data) throws -> LightweightResearchModel {
        guard settings.researchEnabled else {
            throw ResearchGateError.researchDisabled
        }
        modelInitAttemptCount += 1
        do {
            let model = try LightweightResearchModel(artifactData: data)
            gate.invalidate()
            modelLoadCount += 1
            note("model_loaded")
            return model
        } catch {
            modelInitFailureCount += 1
            lastError = "model_init_failed"
            note("model_init_failed")
            throw error
        }
    }

    public func export() async throws -> Data {
        guard settings.researchEnabled, settings.exportArmed else {
            throw ResearchGateError.exportDisabled
        }
        let token = gate.currentEpoch()
        guard gate.isCurrent(token) else { throw ResearchGateError.cancelled }
        let exportHook = beforeExportHook
        beforeExportHook = nil
        if let exportHook {
            await exportHook()
        }
        guard gate.isCurrent(token), settings.researchEnabled, settings.exportArmed else {
            throw ResearchGateError.cancelled
        }
        do {
            let data = try await storage.exportJSON()
            guard gate.isCurrent(token), settings.researchEnabled, settings.exportArmed else {
                throw ResearchGateError.cancelled
            }
            settings = ResearchSettingsReducer.reduce(settings, .exportConsumed)
            syncGate()
            return data
        } catch let error as ResearchGateError {
            throw error
        } catch {
            writeFailed = true
            lastError = "storage_export_failed"
            note("storage_export_failed")
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
    }

    public func deleteResearchData() async throws {
        guard settings.researchEnabled, settings.deleteArmed else {
            throw ResearchGateError.deleteDisabled
        }
        try await deleteStoredResearchData(consumeArm: true)
    }

    /// User-requested deletion. Valid while research is disabled. A wrong phrase
    /// is refused before any storage access. Success does not enable research.
    public func deleteExistingResearchData(_ request: ExplicitResearchDeletion) async throws {
        guard request.phrase == ExplicitResearchDeletion.requiredPhrase else {
            throw ResearchGateError.deleteDisabled
        }
        try await deleteStoredResearchData(consumeArm: settings.deleteArmed)
    }

    public func presentation(modelProvenance: ModelProvenance?) -> ResearchSettingsViewState {
        ResearchSettingsPresenter.present(
            settings: settings,
            operatingState: operatingState,
            storedRecordCount: storedRecordCount,
            lastEvaluation: lastEvaluation,
            evictedCount: recordsEvictedByRetention,
            lastError: lastError,
            latestResource: resourceRing.contents.last,
            modelProvenance: modelProvenance
        )
    }

    public static func makePumpDisabledHarness(directoryURL: URL) -> ResearchSession {
        ResearchSession(storage: ResearchStorage(directoryURL: directoryURL))
    }

    private func deleteStoredResearchData(consumeArm: Bool) async throws {
        gate.invalidate()
        do {
            try await storage.deleteAll()
            recordsEvictedByRetention = 0
            lastEvaluation = nil
            evaluationAggregate = StreamingEvaluationAggregate()
            writeFailed = false
            lastError = nil
            integrity = .empty
            storedRecordCount = .known(0)
            if consumeArm {
                settings.deleteArmed = false
                settings.exportArmed = false
            }
            note("research_data_deleted")
            refreshOperatingState()
        } catch {
            writeFailed = true
            lastError = "storage_delete_failed"
            note("storage_delete_failed")
            refreshOperatingState()
            throw ResearchGateError.storageFailure
        }
    }

    private func currentRetention() -> RetentionPolicy {
        RetentionPolicy(
            enabled: settings.retentionEnabled,
            maxRecords: settings.retentionMaxRecords,
            maxAgeSeconds: nil
        )
    }

    private func inspectStorage() async {
        do {
            let summary = try await storage.inspect()
            integrity = summary.integrity == .empty ? .empty : .ok
            storedRecordCount = .known(summary.count)
            if summary.integrity == .empty {
                storedRecordCount = .known(0)
            }
        } catch {
            integrity = .corrupt
            storedRecordCount = .unknown
            lastError = "storage_corrupt"
            note("storage_corrupt")
        }
    }

    private func refreshCountFromCache() async {
        do {
            let summary = try await storage.inspect()
            integrity = summary.count == 0 ? .empty : .ok
            storedRecordCount = .known(summary.count)
        } catch {
            integrity = .corrupt
            storedRecordCount = .unknown
            lastError = "storage_corrupt"
        }
    }

    private func suspends(for sample: ResourceSample) -> Bool {
        if let budget = memoryBudgetBytes,
           case .known(let bytes) = sample.residentMemoryBytes,
           bytes > budget
        {
            return true
        }
        if case .known(let thermal) = sample.thermalState, thermal == "critical" {
            return true
        }
        if case .known(let lowPower) = sample.lowPowerMode, lowPower {
            return true
        }
        return false
    }

    private func refreshOperatingState() {
        if !settings.researchEnabled {
            operatingState = .disabled
            return
        }
        if integrity == .corrupt || writeFailed {
            operatingState = .storageFailure
        } else if suspendedForResources {
            operatingState = .suspended
        } else {
            operatingState = .observational
        }
    }

    private func syncGate() {
        gate.setEnabled(settings.researchEnabled)
        gate.notePermissions(
            consent: settings.researchEnabled && settings.contextualDataConsent,
            historical: settings.researchEnabled && settings.historicalResultsVisible,
            exportArmed: settings.researchEnabled && settings.exportArmed
        )
    }

    private func note(_ message: String) {
        diagnosticRing.append(message)
    }
}
