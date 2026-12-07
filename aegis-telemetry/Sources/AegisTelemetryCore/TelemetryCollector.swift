import Foundation

public final class TelemetryCollector {
    public private(set) var operatingState: TelemetryOperatingState = .disabled
    public private(set) var hasUserConsent: Bool = false
    public private(set) var lastErrorMessage: String? = nil

    private let provider: HealthKitDataProvider
    private let storage: TelemetryStorage
    private let nowProvider: () -> Int64
    private var snapshot: TelemetryStoreSnapshot

    public init(
        provider: HealthKitDataProvider,
        storage: TelemetryStorage,
        nowProvider: @escaping () -> Int64 = { Int64(Date().timeIntervalSince1970) }
    ) {
        self.provider = provider
        self.storage = storage
        self.nowProvider = nowProvider
        self.snapshot = storage.loadSnapshot()
    }

    public func setConsent(_ granted: Bool) {
        hasUserConsent = granted
        if !granted {
            operatingState = .disabled
        }
    }

    public func enableTelemetry(scopes: Set<TelemetryScope>) async {
        guard hasUserConsent else {
            operatingState = .disabled
            lastErrorMessage = "Explicit consent required before accessing HealthKit."
            return
        }
        guard provider.writeShareTypeIdentifiers.isEmpty else {
            operatingState = .error
            lastErrorMessage = "Safety violation: write share set must be empty."
            return
        }
        do {
            let ok = try await provider.requestReadOnlyAuthorization(scopes: scopes)
            operatingState = ok ? .telemetryOnly : .suspended
            lastErrorMessage = nil
        } catch {
            operatingState = .error
            lastErrorMessage = "\(error)"
        }
    }

    public func disableTelemetry() {
        operatingState = .disabled
    }

    public func pollScope(
        _ scope: TelemetryScope,
        lifecycleState: CollectorLifecycleState,
        protectedDataAvailable: Bool = true
    ) async {
        guard operatingState == .telemetryOnly, hasUserConsent else { return }
        if lifecycleState == .background {
            snapshot.backgroundWakeCount += 1
        }
        let priorAnchor = snapshot.anchorsByScope[scope.rawValue]
        let isBackfill = (priorAnchor == nil)
        do {
            let batch = try await provider.fetchAnchoredChanges(
                scope: scope,
                anchorToken: priorAnchor
            )
            let nowUTC = nowProvider()

            for ev in batch.addedOrUpdated {
                let dedupKey = ev.syncIdentifier ?? ev.uuid
                if var existing = snapshot.recordsByKey[dedupKey] {
                    // Immutable firstObservedUTC: NEVER overwrite on revision/duplicate!
                    existing.lastObservedUTC = nowUTC
                    existing.revisionCount += 1
                    existing.lifecycleState = lifecycleState
                    existing.protectedDataAvailable = protectedDataAvailable
                    snapshot.recordsByKey[dedupKey] = existing
                } else {
                    snapshot.recordsByKey[dedupKey] = TelemetrySampleRecord(
                        sampleUUID: ev.uuid,
                        scope: ev.scope,
                        sourceIdentifier: ev.sourceIdentifier,
                        sourceRevision: ev.sourceRevision,
                        startTimestampUTC: ev.startTimestampUTC,
                        endTimestampUTC: ev.endTimestampUTC,
                        syncIdentifier: ev.syncIdentifier,
                        syncVersion: ev.syncVersion,
                        firstObservedUTC: nowUTC,
                        lastObservedUTC: nowUTC,
                        revisionCount: 1,
                        isDeleted: false,
                        isHistoricalBackfill: isBackfill,
                        lifecycleState: lifecycleState,
                        protectedDataAvailable: protectedDataAvailable
                    )
                }
            }

            for delUUID in batch.deletedUUIDs {
                for (k, var rec) in snapshot.recordsByKey where rec.sampleUUID == delUUID {
                    rec.isDeleted = true
                    rec.lastObservedUTC = nowUTC
                    rec.revisionCount += 1
                    snapshot.recordsByKey[k] = rec
                }
            }

            snapshot.anchorsByScope[scope.rawValue] = batch.newAnchorToken
            try storage.saveSnapshot(snapshot)
            lastErrorMessage = nil
        } catch HealthKitProviderError.authorizationDenied {
            operatingState = .suspended
            lastErrorMessage = "HealthKit authorization revoked or denied."
        } catch HealthKitProviderError.protectedDataUnavailable {
            operatingState = .suspended
            lastErrorMessage = "Protected HealthKit data unavailable while locked."
        } catch {
            operatingState = .error
            lastErrorMessage = "\(error)"
        }
    }

    public func diagnosticsSummary() -> TelemetryDiagnosticsSummary {
        let recs = Array(snapshot.recordsByKey.values)
        return TelemetryDiagnosticsSummary(
            operatingState: operatingState,
            hasUserConsent: hasUserConsent,
            writeShareSetCount: provider.writeShareTypeIdentifiers.count,
            totalRecords: recs.count,
            liveRecords: recs.filter { !$0.isHistoricalBackfill }.count,
            backfillRecords: recs.filter(\.isHistoricalBackfill).count,
            revisedRecords: recs.filter { $0.revisionCount > 1 }.count,
            deletedRecords: recs.filter(\.isDeleted).count,
            backgroundWakeCount: snapshot.backgroundWakeCount,
            lastErrorMessage: lastErrorMessage
        )
    }

    public func exportTelemetryJSON() throws -> Data {
        try storage.exportJSON()
    }

    public func deleteAllData() throws {
        try storage.deleteAllResearchData()
        snapshot = TelemetryStoreSnapshot()
    }
}
