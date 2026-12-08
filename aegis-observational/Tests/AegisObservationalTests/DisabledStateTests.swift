import XCTest
@testable import AegisObservationalCore

final class DisabledStateTests: XCTestCase {
    func testDisabledSessionTouchesNothing() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        let monitor = ResourceMonitor()
        let session = ResearchSession(storage: storage, monitor: monitor)
        checkEqual(await session.operatingState, .disabled)
        checkEqual(await session.integrity, .notInspected)
        checkEqual(await session.storedRecordCount, .unknown)
        checkEqual(await session.modelLoadCount, 0)
        checkEqual(await session.modelInitAttemptCount, 0)
        checkEqual(await session.acceptedIngestCount, 0)
        checkEqual(await session.healthKitAuthorizationCount, 0)
        checkEqual(await session.backgroundTaskCount, 0)
        checkEqual(await session.pollingCycleCount, 0)
        checkEqual(await session.scheduledOperationCount, 0)
        checkEqual(await session.networkSyncCount, 0)
        checkEqual(await storage.contentReadCount, 0)
        checkEqual(await storage.bodyReadCount, 0)
        checkEqual(await monitor.sampleCount, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.appendingPathComponent("manifest.json").path))
        XCTAssertEqual(ResearchFileProtection.policyName, "completeUntilFirstUserAuthentication")
        #if os(Linux)
        XCTAssertFalse(ResearchFileProtection.appliedOnThisPlatform)
        checkFalse(await storage.fileProtectionApplied)
        #endif
        do {
            _ = try await session.loadLightweightModel(from: Data("{}".utf8))
            XCTFail("Expected the disabled gate")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .researchDisabled)
        }
        checkEqual(await session.modelInitAttemptCount, 0)
        checkEqual(await session.modelLoadCount, 0)
    }

    func testExplicitDeletionWhileDisabledDoesNotEnableResearch() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        let record = try SyntheticObservationalProvider().loadRecord(nowUTC: 10)
        _ = try await storage.append(record, retention: .disabled)
        let reads = await storage.contentReadCount
        let session = ResearchSession(storage: storage)
        checkEqual(await storage.contentReadCount, reads)
        checkEqual(await session.integrity, .notInspected)
        XCTAssertThrowsError(try ExplicitResearchDeletion(phrase: "no"))
        checkEqual(await storage.contentReadCount, reads)

        let request = try ExplicitResearchDeletion(phrase: ExplicitResearchDeletion.requiredPhrase)
        try await session.deleteExistingResearchData(request)
        let snapshot = try await storage.loadSnapshot()
        XCTAssertEqual(snapshot.records.count, 0)
        checkEqual(await session.operatingState, .disabled)
        checkFalse(await session.settings.researchEnabled)
        checkEqual(await session.storedRecordCount, .known(0))
        checkEqual(await session.modelLoadCount, 0)
        do {
            _ = try await session.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected research to stay disabled")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .researchDisabled)
        }
    }

    func testDisableDropsInFlightWorkAndStalePublication() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        let session = ResearchSession(storage: storage, now: { 10 })
        await session.send(.setResearchEnabled(true))
        await session.setBeforeStoreHook {
            await session.send(.setResearchEnabled(false))
        }
        do {
            _ = try await session.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected cancellation")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .cancelled)
        }
        checkEqual(try await storage.loadSnapshot().records.count, 0)
        checkEqual(await session.operatingState, .disabled)
        checkEqual(await session.acceptedIngestCount, 0)
        checkNil(await session.lastEvaluation)

        await session.send(.setResearchEnabled(true))
        let epoch = await session.currentEpoch()
        await session.send(.setResearchEnabled(false))
        let evaluation = RetrospectiveEvaluation(
            recordID: "stale",
            modelID: "stale",
            abstained: true,
            abstentionReasons: ["stale"],
            horizonComparisons: []
        )
        let published = await session.publishIfCurrent(epoch: epoch, evaluation: [evaluation])
        XCTAssertFalse(published)
        checkNil(await session.lastEvaluation)
        checkEqual(await session.operatingState, .disabled)
        checkEqual(await session.modelLoadCount, 0)
    }

    func testDiagnosticRingStaysBounded() async throws {
        let clock = StepClock()
        let session = ResearchSession(
            storage: ResearchStorage(directoryURL: try makeTempDir()),
            diagnosticCapacity: 32,
            now: { clock.next() }
        )
        await session.send(.setResearchEnabled(true))
        for _ in 0..<40 {
            _ = try await session.sampleResources()
        }
        let samples = await session.resourceSamples
        XCTAssertEqual(samples.count, 32)
        XCTAssertEqual(samples.first?.timestampUTC, 9)
        XCTAssertEqual(samples.last?.timestampUTC, 40)
    }

    func testSourcesDoNotScheduleBackgroundOrNetworkWork() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources")
        let banned = ["URLSession", "BGTaskScheduler", "NSPersistentContainer", "CKContainer", "Timer.scheduledTimer", "sqlite3"]
        guard let enumerator = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) else {
            return XCTFail("Missing sources")
        }
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            let text = try String(contentsOf: url, encoding: .utf8)
            for token in banned {
                XCTAssertFalse(text.contains(token), "\(url.lastPathComponent) contains \(token)")
            }
        }
    }

    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}

private final class StepClock: @unchecked Sendable {
    var value: Int64 = 0
    func next() -> Int64 {
        value += 1
        return value
    }
}
