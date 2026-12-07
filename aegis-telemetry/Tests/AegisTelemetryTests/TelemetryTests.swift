import Foundation
import XCTest
@testable import AegisTelemetryCore

final class TelemetryTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("aegis_tel_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    func testDisabledByDefaultAndEmptyWriteSet() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let provider = MockHealthKitProvider()
        let collector = TelemetryCollector(
            provider: provider,
            storage: TelemetryStorage(directoryURL: dir)
        )
        XCTAssertEqual(collector.operatingState, .disabled)
        XCTAssertEqual(provider.writeShareTypeIdentifiers.count, 0)
        await collector.enableTelemetry(scopes: [.bloodGlucose])
        XCTAssertEqual(collector.operatingState, .disabled)
    }

    func testBackfillVsLiveImmutableFirstObservedAndRevisions() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let provider = MockHealthKitProvider()
        var clock: Int64 = 1_700_000_000
        let collector = TelemetryCollector(
            provider: provider,
            storage: TelemetryStorage(directoryURL: dir),
            nowProvider: { clock }
        )
        collector.setConsent(true)
        await collector.enableTelemetry(scopes: [.bloodGlucose])
        XCTAssertEqual(collector.operatingState, .telemetryOnly)

        provider.batchesByScope[.bloodGlucose] = [
            AnchoredBatch(
                addedOrUpdated: [
                    RawHealthSampleEvent(
                        uuid: "u-backfill",
                        scope: .bloodGlucose,
                        sourceIdentifier: "com.dexcom.G7",
                        sourceRevision: "1.0",
                        startTimestampUTC: 1_699_900_000,
                        endTimestampUTC: 1_699_900_000,
                        syncIdentifier: "sync-bf",
                        syncVersion: 1
                    ),
                ],
                deletedUUIDs: [],
                newAnchorToken: "a1"
            ),
            AnchoredBatch(
                addedOrUpdated: [
                    RawHealthSampleEvent(
                        uuid: "u-live",
                        scope: .bloodGlucose,
                        sourceIdentifier: "com.trio",
                        sourceRevision: "1.0",
                        startTimestampUTC: 1_700_000_030,
                        endTimestampUTC: 1_700_000_030,
                        syncIdentifier: "sync-live",
                        syncVersion: 1
                    ),
                ],
                deletedUUIDs: [],
                newAnchorToken: "a2"
            ),
            // Duplicate / revised syncIdentifier must NOT overwrite firstObservedUTC
            AnchoredBatch(
                addedOrUpdated: [
                    RawHealthSampleEvent(
                        uuid: "u-live-rev",
                        scope: .bloodGlucose,
                        sourceIdentifier: "com.trio",
                        sourceRevision: "1.0",
                        startTimestampUTC: 1_700_000_030,
                        endTimestampUTC: 1_700_000_030,
                        syncIdentifier: "sync-live",
                        syncVersion: 1
                    ),
                ],
                deletedUUIDs: ["u-backfill"],
                newAnchorToken: "a3"
            ),
        ]

        await collector.pollScope(.bloodGlucose, lifecycleState: .foreground)
        clock = 1_700_000_060
        await collector.pollScope(.bloodGlucose, lifecycleState: .background)
        clock = 1_700_000_360
        await collector.pollScope(.bloodGlucose, lifecycleState: .background)

        let diag = collector.diagnosticsSummary()
        XCTAssertEqual(diag.totalRecords, 2)
        XCTAssertEqual(diag.backfillRecords, 1)
        XCTAssertEqual(diag.liveRecords, 1)
        XCTAssertEqual(diag.revisedRecords, 2)
        XCTAssertEqual(diag.deletedRecords, 1)
        XCTAssertEqual(diag.backgroundWakeCount, 2)

        let exported = try collector.exportTelemetryJSON()
        let snap = try JSONDecoder().decode(TelemetryStoreSnapshot.self, from: exported)
        XCTAssertEqual(snap.recordsByKey["sync-live"]?.firstObservedUTC, 1_700_000_060)
        XCTAssertEqual(snap.recordsByKey["sync-live"]?.lastObservedUTC, 1_700_000_360)
        XCTAssertEqual(snap.anchorsByScope[TelemetryScope.bloodGlucose.rawValue], "a3")

        try collector.deleteAllData()
        XCTAssertEqual(collector.diagnosticsSummary().totalRecords, 0)
    }

    func testRevocationStorageFailureAndBoundedRetention() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let provider = MockHealthKitProvider()
        let storage = TelemetryStorage(directoryURL: dir, maxRecords: 2)
        let collector = TelemetryCollector(provider: provider, storage: storage)
        collector.setConsent(true)
        await collector.enableTelemetry(scopes: [.heartRate])

        provider.batchesByScope[.heartRate] = [
            AnchoredBatch(
                addedOrUpdated: [
                    RawHealthSampleEvent(
                        uuid: "h1", scope: .heartRate, sourceIdentifier: "Watch",
                        sourceRevision: "1", startTimestampUTC: 1, endTimestampUTC: 1
                    ),
                    RawHealthSampleEvent(
                        uuid: "h2", scope: .heartRate, sourceIdentifier: "Watch",
                        sourceRevision: "1", startTimestampUTC: 2, endTimestampUTC: 2
                    ),
                    RawHealthSampleEvent(
                        uuid: "h3", scope: .heartRate, sourceIdentifier: "Watch",
                        sourceRevision: "1", startTimestampUTC: 3, endTimestampUTC: 3
                    ),
                ],
                deletedUUIDs: [],
                newAnchorToken: "a1"
            ),
        ]
        await collector.pollScope(.heartRate, lifecycleState: .background)
        XCTAssertEqual(storage.loadSnapshot().recordsByKey.count, 2)

        storage.simulateWriteFailure = true
        await collector.pollScope(.heartRate, lifecycleState: .foreground)
        XCTAssertEqual(collector.operatingState, .error)

        storage.simulateWriteFailure = false
        await collector.enableTelemetry(scopes: [.heartRate])
        provider.authorizationGranted = false
        await collector.pollScope(.heartRate, lifecycleState: .foreground)
        XCTAssertEqual(collector.operatingState, .suspended)
    }
}
