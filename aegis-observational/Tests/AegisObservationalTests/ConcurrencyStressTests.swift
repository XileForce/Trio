import XCTest
@testable import AegisObservationalCore

final class ConcurrencyStressTests: XCTestCase {
    func testRapidEnableDisableLeavesResearchOff() async throws {
        let session = ResearchSession(storage: ResearchStorage(directoryURL: try makeTempDir()))
        for _ in 0..<30 {
            await session.send(.setResearchEnabled(true))
            await session.send(.setResearchEnabled(false))
        }
        checkEqual(await session.operatingState, .disabled)
        checkEqual(await session.modelLoadCount, 0)
        do {
            _ = try await session.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected the disabled gate")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .researchDisabled)
        }
    }

    func testConcurrentIngestStaysInsideTheRetentionCeiling() async throws {
        let directory = try makeTempDir()
        let session = ResearchSession(storage: ResearchStorage(directoryURL: directory), now: { 80 })
        await session.send(.setResearchEnabled(true))
        await session.send(.setRetentionEnabled(true))
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<20 {
                group.addTask {
                    _ = try? await session.ingest(from: SyntheticObservationalProvider())
                }
            }
        }
        let count = try await ResearchStorage(directoryURL: directory).loadSnapshot().records.count
        XCTAssertLessThanOrEqual(count, 500)
        XCTAssertGreaterThan(count, 0)
    }

    func testConsentRevocationBeforeCommitWithholdsWearableContext() async throws {
        let session = ResearchSession(storage: ResearchStorage(directoryURL: try makeTempDir()), now: { 11 })
        await session.send(.setResearchEnabled(true))
        await session.send(.setContextualDataConsent(true))
        await session.setBeforeStoreHook {
            await session.send(.setContextualDataConsent(false))
        }
        do {
            _ = try await session.ingest(from: SyntheticObservationalProvider(includeWearable: true))
            XCTFail("Expected cancellation when consent is revoked before commit")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .cancelled)
        }
        checkTrue(await session.settings.researchEnabled)
        checkFalse(await session.settings.contextualDataConsent)
        checkEqual(await session.acceptedIngestCount, 0)
    }

    func testInterruptedEvaluationDoesNotPublish() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        _ = try await storage.append(try SyntheticObservationalProvider().loadRecord(nowUTC: 1), retention: .disabled)
        _ = try await storage.append(try SyntheticObservationalProvider().loadRecord(nowUTC: 2), retention: .disabled)
        let session = ResearchSession(storage: storage, now: { 3 })
        await session.send(.setResearchEnabled(true))
        await session.send(.setHistoricalResultsVisible(true))
        await session.setBeforeEvaluationHook { index in
            if index == 0 {
                await session.send(.setResearchEnabled(false))
            }
        }
        do {
            _ = try await session.evaluate(using: try makeEvaluator())
            XCTFail("Expected cancellation")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .cancelled)
        }
        checkNil(await session.lastEvaluation)
        checkEqual(await session.operatingState, .disabled)
    }

    func testConcurrentExportAndDeleteLeaveAConsistentStore() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        let session = ResearchSession(storage: storage, now: { 15 })
        await session.send(.setResearchEnabled(true))
        _ = try await session.ingest(from: SyntheticObservationalProvider())
        await session.send(.setExportArmed(true))
        await session.send(.setDeleteArmed(true))
        let exportTask = Task { try await session.export() }
        let deleteTask = Task { try await session.deleteResearchData() }
        let exported = await exportTask.result
        let deleted = await deleteTask.result
        if case .success(let data) = exported {
            XCTAssertNoThrow(try JSONDecoder().decode(ResearchStoreSnapshot.self, from: data))
        }
        if case .failure(let error) = deleted {
            XCTFail("Delete failed: \(error)")
        }
        checkEqual(try await storage.loadSnapshot().records.count, 0)
    }

    func testStorageFailureModelFailureAndResourcePressure() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        _ = try await storage.append(try SyntheticObservationalProvider().loadRecord(nowUTC: 4), retention: .disabled)
        await storage.setSimulateWriteFailure(true)
        let session = ResearchSession(storage: storage, now: { 5 })
        await session.send(.setResearchEnabled(true))
        do {
            _ = try await session.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected storage failure")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .storageFailure)
        }
        checkEqual(try await ResearchStorage(directoryURL: directory).loadSnapshot().records.count, 1)
        let reads = await storage.contentReadCount
        do {
            _ = try await session.loadLightweightModel(from: Data("nope".utf8))
            XCTFail("Expected model initialization failure")
        } catch {
            XCTAssertTrue(error is LightweightModelError)
        }
        checkEqual(await session.modelLoadCount, 0)
        checkEqual(await session.modelInitFailureCount, 1)
        checkEqual(await storage.contentReadCount, reads)

        let critical = ResearchSession(
            storage: ResearchStorage(directoryURL: try makeTempDir()),
            monitor: ResourceMonitor(thermalOverride: "critical"),
            now: { 6 }
        )
        await critical.send(.setResearchEnabled(true))
        do {
            _ = try await critical.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected thermal suspension")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .resourceSuspended)
        }

        let lowPower = ResearchSession(
            storage: ResearchStorage(directoryURL: try makeTempDir()),
            monitor: ResourceMonitor(lowPowerOverride: true),
            now: { 7 }
        )
        await lowPower.send(.setResearchEnabled(true))
        do {
            _ = try await lowPower.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected low-power suspension")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .resourceSuspended)
        }
    }

    func testOwnershipTokens() {
        XCTAssertEqual(ConcurrencyOwnership.session, "actor")
        XCTAssertEqual(ConcurrencyOwnership.storage, "actor")
        XCTAssertEqual(ConcurrencyOwnership.resourceMonitor, "actor")
        XCTAssertEqual(ConcurrencyOwnership.settingsReducer, "pure-function")
        XCTAssertEqual(ConcurrencyOwnership.retrospectiveEvaluation, "sendable-value")
        XCTAssertEqual(ConcurrencyOwnership.modelInitialization, "session-actor-explicit")
        XCTAssertEqual(ConcurrencyOwnership.swiftUI, "main-actor")
    }

    private func makeEvaluator() throws -> ArchivedNativeTrajectoryEvaluator {
        ArchivedNativeTrajectoryEvaluator(
            provenance: try ModelProvenance(
                modelID: "archived-native-trajectory",
                modelVersion: "phase2c",
                artifactHash: .unknown
            )
        )
    }

    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
