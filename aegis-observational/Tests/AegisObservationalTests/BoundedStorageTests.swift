import XCTest
@testable import AegisObservationalCore

final class BoundedStorageTests: XCTestCase {
    func testByteCeilingRefusesWithoutRetentionAndEvictsWithRetention() async throws {
        let base = try makeRecord(id: "r1", at: 10)
        let next = try makeRecord(id: "r2", at: 20)
        let probeDirectory = try makeTempDir()
        let probe = ResearchStorage(directoryURL: probeDirectory, hardByteCeiling: 50_000_000)
        _ = try await probe.append(base, retention: .disabled)
        let oneRecord = await probe.logicalByteCount
        _ = try await probe.append(next, retention: .disabled)
        let twoRecords = await probe.logicalByteCount
        XCTAssertGreaterThan(twoRecords, oneRecord)

        let refuseDirectory = try makeTempDir()
        let refusing = ResearchStorage(directoryURL: refuseDirectory, hardByteCeiling: oneRecord)
        _ = try await refusing.append(base, retention: .disabled)
        do {
            _ = try await refusing.append(next, retention: .disabled)
            XCTFail("Expected the byte ceiling")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .byteCeilingReached(oneRecord))
        }
        checkEqual(try await refusing.loadSnapshot().records.map(\.recordID), ["r1"])

        let evictDirectory = try makeTempDir()
        let evicting = ResearchStorage(
            directoryURL: evictDirectory,
            hardRecordCeiling: 50,
            hardByteCeiling: twoRecords - 1
        )
        _ = try await evicting.append(base, retention: RetentionPolicy(enabled: true, maxRecords: 10))
        _ = try await evicting.append(next, retention: RetentionPolicy(enabled: true, maxRecords: 10))
        let kept = try await evicting.loadSnapshot()
        XCTAssertEqual(kept.records.map(\.recordID), ["r2"])
        checkLessOrEqual(await evicting.logicalByteCount, twoRecords - 1)
    }

    func testHardRecordCeilingWinsOverALargerRetentionMax() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory, hardRecordCeiling: 2)
        let policy = RetentionPolicy(enabled: true, maxRecords: 50)
        _ = try await storage.append(try makeRecord(id: "a", at: 1), retention: policy)
        _ = try await storage.append(try makeRecord(id: "b", at: 2), retention: policy)
        _ = try await storage.append(try makeRecord(id: "c", at: 3), retention: policy)
        checkEqual(try await storage.loadSnapshot().records.map(\.recordID), ["b", "c"])
    }

    func testAgeRetentionDropsOlderRecords() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        let policy = RetentionPolicy(enabled: true, maxRecords: 20, maxAgeSeconds: 50)
        _ = try await storage.append(try makeRecord(id: "old", at: 0), retention: policy)
        _ = try await storage.append(try makeRecord(id: "mid", at: 40), retention: policy)
        _ = try await storage.append(try makeRecord(id: "new", at: 100), retention: policy)
        checkEqual(try await storage.loadSnapshot().records.map(\.recordID), ["new"])
    }

    func testProvenanceIsStoredOnce() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        _ = try await storage.append(try makeRecord(id: "r1", at: 1), retention: .disabled)
        _ = try await storage.append(try makeRecord(id: "r2", at: 2), retention: .disabled)
        let provenance = directory.appendingPathComponent("provenance")
        let files = try FileManager.default.contentsOfDirectory(at: provenance, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "json" }
        XCTAssertEqual(files.count, 1)
        let snapshot = try await storage.loadSnapshot()
        XCTAssertEqual(snapshot.records[0].provenance, snapshot.records[1].provenance)
    }

    func testIncrementalQueryDoesNotReadUnmatchedBodies() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        _ = try await storage.append(try makeRecord(id: "a", at: 1), retention: .disabled)
        _ = try await storage.append(try makeRecord(id: "b", at: 2), retention: .disabled)
        _ = try await storage.append(try makeRecord(id: "c", at: 3), retention: .disabled)
        let before = await storage.bodyReadCount
        let locators = try await storage.locators(archivedFrom: 2, archivedThrough: 2)
        XCTAssertEqual(locators.map(\.recordID), ["b"])
        checkEqual(await storage.bodyReadCount, before)
        _ = try await storage.loadRecord(sequence: locators[0].sequence)
        checkEqual(await storage.bodyReadCount, before + 1)
    }

    func testChecksumMismatchIsCorruptAndNotRewrittenEmpty() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        _ = try await storage.append(try makeRecord(id: "r1", at: 5), retention: .disabled)
        let file = directory.appendingPathComponent("records/1.json")
        var bytes = try Data(contentsOf: file)
        bytes[0] ^= 0xff
        try bytes.write(to: file)
        let reader = ResearchStorage(directoryURL: directory)
        do {
            _ = try await reader.loadSnapshot()
            XCTFail("Expected a checksum failure")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .corrupt("checksum_mismatch"))
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: directory.appendingPathComponent("manifest.json").path))
    }

    func testLegacySnapshotMigratesAndUnsupportedManifestIsRejected() async throws {
        let directory = try makeTempDir()
        let record = try makeRecord(id: "legacy", at: 7)
        let snapshot = ResearchStoreSnapshot(records: [record], integrity: .ok)
        let legacy = directory.appendingPathComponent("aegis_observational_store.json")
        try JSONEncoder().encode(snapshot).write(to: legacy)
        let storage = ResearchStorage(directoryURL: directory)
        let loaded = try await storage.loadSnapshot()
        XCTAssertEqual(loaded.records.map(\.recordID), ["legacy"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacy.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacy.path + ".migrated"))

        let broken = try makeTempDir()
        let manifest = """
        {"entries":[],"logicalBytes":0,"nextSequence":1,"provenances":[],"schemaVersion":99}
        """
        try FileManager.default.createDirectory(at: broken, withIntermediateDirectories: true)
        try Data(manifest.utf8).write(to: broken.appendingPathComponent("manifest.json"))
        do {
            _ = try await ResearchStorage(directoryURL: broken).loadSnapshot()
            XCTFail("Expected an unsupported manifest")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .corrupt("unsupported_store_schema"))
        }
    }

    private func makeRecord(id: String, at archivedAt: Int64) throws -> ObservationalResearchRecord {
        let base = try SyntheticObservationalProvider().loadRecord(nowUTC: 10)
        return ObservationalResearchRecord(
            recordID: id,
            archivedAtUTC: archivedAt,
            provenance: base.provenance,
            cgmHistory: base.cgmHistory,
            confirmedInsulinHistory: base.confirmedInsulinHistory,
            iobEstimates: base.iobEstimates,
            cobEstimates: base.cobEstimates,
            nativePredictionTrajectories: base.nativePredictionTrajectories,
            algorithmDeterminations: base.algorithmDeterminations,
            sensitivityCalculations: base.sensitivityCalculations,
            wearableContext: base.wearableContext
        )
    }

    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
