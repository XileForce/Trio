import Foundation
import XCTest
@testable import AegisObservationalCore

/// Verifies segmented long-duration archive behavior using a small synthetic
/// segment size. All content is synthetic engineering data.
final class SegmentedArchiveTests: XCTestCase {
    private func body(_ id: String, _ value: Int = 1) -> [String: Any] {
        ["record_id": id, "value": value, "evidence_classification": "synthetic_fixture"]
    }

    private func publish(_ id: String, value: Int = 1, root: URL, writer: SyntheticShadowArchive.Writer? = nil) throws -> String {
        try SyntheticShadowArchive.publish(record: body(id, value), id: id, root: root, writer: writer)
    }

    private func makeRoot() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }

    private func generationDirs(_ root: URL) -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: root.path).filter {
            UUID(uuidString: $0) != nil
        }) ?? []
    }

    private func segmentFiles(_ root: URL) -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: root.path).filter {
            $0.hasPrefix("segment_") && $0.hasSuffix(".json")
        }) ?? []
    }

    private func fill(_ count: Int, root: URL, writer: SyntheticShadowArchive.Writer, prefix: String = "r") throws {
        for i in 0..<count { _ = try publish("\(prefix)\(i)", root: root, writer: writer) }
    }

    func testWorkingSetAtCacheLimitSealsWithoutDiscardingCache() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        for i in 0..<4 { _ = try publish("bulk\(i)", root: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, cacheLimit: 4, segmentSize: 2)
        _ = try publish("cold", root: root, writer: writer)
        XCTAssertEqual(writer.rebuilds, 1)
        XCTAssertEqual(writer.sealedGenerationCount, 4)
        try fill(3, root: root, writer: writer, prefix: "warm")
        XCTAssertEqual(writer.rebuilds, 1, "an active set of exactly cacheLimit must not force warm rebuilds")
    }

    func testEmptyArchivePublishesWithoutSegments() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 4)
        _ = try publish("first", root: root, writer: writer)
        XCTAssertEqual(segmentFiles(root).count, 0)
        XCTAssertEqual(generationDirs(root).count, 1)
    }

    func testSegmentSealsAtBoundaryAndIsVerifiable() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 4)
        try fill(3, root: root, writer: writer)
        XCTAssertEqual(segmentFiles(root).count, 0)
        try fill(1, root: root, writer: writer, prefix: "r3")
        XCTAssertEqual(segmentFiles(root).count, 1, "sealing at 4 generations")
        XCTAssertEqual(writer.seals, 1)
        XCTAssertEqual(writer.sealedGenerationCount, 4)
        // The sealed manifest validates: structure, chain, contents.
        let data = try Data(contentsOf: root.appendingPathComponent(segmentFiles(root)[0]))
        let parsed = try SyntheticShadowArchive.parseSegment(data, expectedIndex: 1, previousSHA256: "")
        XCTAssertEqual(parsed.generations.count, 4)
        XCTAssertEqual(parsed.previousSHA256, "")
        // Re-sealing identical content is byte-identical (idempotent recovery invariant).
        let regeneration = try SyntheticShadowArchive.segmentManifestBytes(
            index: 1, previousSegmentSHA256: "",
            generations: parsed.generations.mapValues { [
                "record_id": $0.recordID, "record_digest": $0.recordDigest, "archive_sha256": $0.archiveSHA256,
            ] })
        XCTAssertEqual(regeneration, data)
    }

    func testIdenticalReplayAcrossSegmentBoundary() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        let digest = try publish("repeat", root: root, writer: writer)
        try fill(2, root: root, writer: writer) // seals "repeat" + r0 into segment 1 boundary path
        XCTAssertEqual(try publish("repeat", root: root, writer: writer), digest)
    }

    func testConflictingDuplicateAcrossSegmentBoundaryRejected() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        _ = try publish("conflict", root: root, writer: writer)
        try fill(3, root: root, writer: writer)
        XCTAssertGreaterThanOrEqual(writer.sealedGenerationCount, 2)
        XCTAssertThrowsError(try publish("conflict", value: 99, root: root, writer: writer))
        // Original content preserved.
        let generation = generationDirs(root).first {
            (try? Data(contentsOf: root.appendingPathComponent($0).appendingPathComponent("shadow_forecasts.jsonl")))
                .map { String(decoding: $0, as: UTF8.self).contains("\"conflict\"") } == true
        }
        XCTAssertNotNil(generation)
    }

    func testCorruptedSealedPayloadDetectedAtReconstruction() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(2, root: root, writer: writer)
        XCTAssertEqual(writer.seals, 1)
        // Restart cold: valid baseline.
        let restarted = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        XCTAssertThrowsError(try publish("r0", value: 2, root: root, writer: restarted))
        // Corrupt a sealed generation's payload externally.
        let sealedName = generationDirs(root).first { name in
            guard let data = try? Data(contentsOf: root.appendingPathComponent(name).appendingPathComponent("archive_manifest.json")),
                  let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let digests = body["record_digests"] as? [String: String] else { return false }
            return digests.keys.contains("r0")
        }!
        let payloadPath = root.appendingPathComponent(sealedName).appendingPathComponent("shadow_forecasts.jsonl")
        let original = try Data(contentsOf: payloadPath)
        try Data("tampered\n".utf8).write(to: payloadPath, options: .atomic)
        // Documented trust boundary: edits inside sealed generations are detected
        // at cold reconstruction (a fresh writer), not on every warm publish.
        let cold = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        XCTAssertThrowsError(try publish("newrecord", root: root, writer: cold))
        try original.write(to: payloadPath, options: .atomic)
    }

    func testCorruptedSegmentManifestRejected() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(2, root: root, writer: writer)
        XCTAssertEqual(segmentFiles(root).count, 1)
        let segmentPath = root.appendingPathComponent(segmentFiles(root)[0])
        let original = try Data(contentsOf: segmentPath)
        var mutated = original
        mutated[mutated.startIndex + 40] ^= 0x01
        try mutated.write(to: segmentPath, options: .atomic)
        let restarted = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        XCTAssertThrowsError(try publish("anything", root: root, writer: restarted))
        try original.write(to: segmentPath, options: .atomic)
    }

    func testMissingGenerationDetected() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(2, root: root, writer: writer)
        let first = generationDirs(root).first!
        try FileManager.default.removeItem(at: root.appendingPathComponent(first))
        XCTAssertThrowsError(try publish("late", root: root, writer: writer))
    }

    func testMissingSealedSegmentRejected() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(4, root: root, writer: writer)
        XCTAssertEqual(segmentFiles(root).count, 2)
        // Remove the first segment: non-contiguous layout must be rejected.
        try FileManager.default.removeItem(at: root.appendingPathComponent(segmentFiles(root).sorted()[0]))
        let restarted = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        XCTAssertThrowsError(try publish("late", root: root, writer: restarted))
    }

    func testInterruptedSealingRecovery() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(1, root: root, writer: writer)
        // Simulate an interrupted seal: a dangling pending file.
        let pending = root.appendingPathComponent(".segment_0001.json.pending")
        try Data("partial".utf8).write(to: pending)
        // Continuing publication must succeed and produce a valid sealed segment.
        _ = try publish("r1", root: root, writer: writer)
        XCTAssertEqual(segmentFiles(root).count, 1)
        let data = try Data(contentsOf: root.appendingPathComponent(segmentFiles(root)[0]))
        XCTAssertNoThrow(try SyntheticShadowArchive.parseSegment(data, expectedIndex: 1, previousSHA256: ""))
    }

    func testRestartReconstructsAndDetectsExternalChange() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(3, root: root, writer: writer)
        let restarted = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        XCTAssertThrowsError(try publish("r0", value: 5, root: root, writer: restarted))
        XCTAssertEqual(restarted.rebuilds, 1)
        // External write through the scan path, then conflict detection still works.
        _ = try publish("external", root: root, writer: nil)
        XCTAssertThrowsError(try publish("external", value: 2, root: root, writer: restarted))
        XCTAssertEqual(restarted.rebuilds, 2)
    }

    func testPublicationAfterSealStaysFastAndBounded() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 4)
        try fill(12, root: root, writer: writer)
        XCTAssertEqual(segmentFiles(root).count, 3)
        // Working set bounded: per-generation stamps cover only the active window.
        XCTAssertLessThanOrEqual(writer.cacheEntries, 4)
        // Publication still works and conflict detection spans segments.
        XCTAssertThrowsError(try publish("r0", value: 3, root: root, writer: writer))
        XCTAssertNoThrow(try publish("brand-new", root: root, writer: writer))
    }

    func testScanPathFullyVerifiesHistoricalPayloads() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        _ = try publish("scan-test", root: root, writer: writer)
        // Unified scan path: identical replay returns the same digest.
        let replay = try publish("scan-test", root: root, writer: nil)
        let original = try publish("scan-test", root: root, writer: writer)
        XCTAssertEqual(replay, original)
        XCTAssertThrowsError(try publish("scan-test", value: 7, root: root, writer: nil))
    }

    func testActiveWorkingSetStampsDetectExternalEdits() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 100)
        _ = try publish("kept", root: root, writer: writer)
        let name = generationDirs(root).first!
        let payload = root.appendingPathComponent(name).appendingPathComponent("shadow_forecasts.jsonl")
        let original = try Data(contentsOf: payload)
        try Data("edited\n".utf8).write(to: payload, options: .atomic)
        XCTAssertThrowsError(try publish("post-edit", root: root, writer: writer))
        try original.write(to: payload, options: .atomic)
    }

    // MARK: Phase 1.34A history-loss and integrity boundaries

    private func sortedSegments(_ root: URL) -> [String] { segmentFiles(root).sorted() }

    private func remove(_ name: String, _ root: URL) throws {
        try FileManager.default.removeItem(at: root.appendingPathComponent(name))
    }

    func testRemovalOfFirstSegmentRejected() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(6, root: root, writer: writer)
        try remove(sortedSegments(root)[0], root)
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root))
        XCTAssertThrowsError(try publish("late", root: root, writer: writer))
        XCTAssertThrowsError(try publish("late", root: root, writer: SyntheticShadowArchive.Writer(root: root, segmentSize: 2)))
    }

    func testRemovalOfIntermediateSegmentRejected() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(6, root: root, writer: writer)
        try remove(sortedSegments(root)[1], root)
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .segmentLayout("non_contiguous"))
        }
        XCTAssertThrowsError(try publish("late", root: root, writer: SyntheticShadowArchive.Writer(root: root, segmentSize: 2)))
    }

    func testRemovalOfNewestSegmentNeedsIndependentInventory() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(6, root: root, writer: writer)
        let retained = writer.inventory
        XCTAssertEqual(retained.segmentCount, 3)
        XCTAssertEqual(try SyntheticShadowArchive.verifyIntegrity(root: root, expectedInventory: retained).status,
                       .verifiedAgainstIndependentInventory)
        try remove(sortedSegments(root)[2], root)
        // The writer that observed the history detects the loss.
        XCTAssertThrowsError(try publish("late", root: root, writer: writer)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .segmentHistoryIncomplete(expectedSegments: 3, foundSegments: 2))
        }
        // A cold writer given the retained inventory detects it too.
        let cold = SyntheticShadowArchive.Writer(root: root, segmentSize: 2, expectedInventory: retained)
        XCTAssertThrowsError(try publish("late", root: root, writer: cold))
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root, expectedInventory: retained)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .segmentHistoryIncomplete(expectedSegments: 3, foundSegments: 2))
        }
        // Without independent evidence the loss is undetectable; status says so explicitly.
        let report = try SyntheticShadowArchive.verifyIntegrity(root: root)
        XCTAssertEqual(report.status, .consistentWithoutIndependentInventory)
        XCTAssertEqual(report.segmentCount, 2)
    }

    func testRemovalOfAllSegmentsIsNotSilentlyDowngraded() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(4, root: root, writer: writer)
        let retained = writer.inventory
        for name in sortedSegments(root) { try remove(name, root) }
        XCTAssertThrowsError(try publish("late", root: root, writer: writer)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .segmentHistoryIncomplete(expectedSegments: 2, foundSegments: 0))
        }
        let cold = SyntheticShadowArchive.Writer(root: root, segmentSize: 2, expectedInventory: retained)
        XCTAssertThrowsError(try publish("late", root: root, writer: cold))
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root, expectedInventory: retained))
        XCTAssertEqual(try SyntheticShadowArchive.verifyIntegrity(root: root).status, .unsegmentedHistoryUnverified)
        XCTAssertEqual(generationDirs(root).count, 4, "original records are preserved")
    }

    func testInconsistentExpectedInventoryRejected() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(4, root: root, writer: writer)
        let wrong = SegmentInventory(segmentCount: 2, lastSegmentSHA256: String(repeating: "0", count: 64),
                                     sealedGenerationCount: 4)
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root, expectedInventory: wrong)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .segmentInventoryMismatch)
        }
        let cold = SyntheticShadowArchive.Writer(root: root, segmentSize: 2, expectedInventory: wrong)
        XCTAssertThrowsError(try publish("late", root: root, writer: cold)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .segmentInventoryMismatch)
        }
    }

    func testLegitimateLegacyUnsegmentedArchive() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        for i in 0..<3 { _ = try publish("legacy\(i)", root: root) }
        let report = try SyntheticShadowArchive.verifyIntegrity(root: root)
        XCTAssertEqual(report.status, .unsegmentedHistoryUnverified)
        XCTAssertEqual(report.generationCount, 3)
        let empty = SegmentInventory(segmentCount: 0, lastSegmentSHA256: "", sealedGenerationCount: 0)
        XCTAssertEqual(try SyntheticShadowArchive.verifyIntegrity(root: root, expectedInventory: empty).status,
                       .verifiedAgainstIndependentInventory)
        XCTAssertNoThrow(try publish("next", root: root, writer: SyntheticShadowArchive.Writer(root: root, segmentSize: 8)))
    }

    func testFullIntegrityDetectsEveryCorruptionClass() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(3, root: root, writer: writer)
        XCTAssertEqual(try SyntheticShadowArchive.verifyIntegrity(root: root, expectedInventory: writer.inventory).status,
                       .verifiedAgainstIndependentInventory)
        let segment = try SyntheticShadowArchive.parseSegment(
            Data(contentsOf: root.appendingPathComponent(sortedSegments(root)[0])), expectedIndex: 1, previousSHA256: "")
        let sealed = segment.generations.keys.sorted()[0]
        let active = generationDirs(root).first { segment.generations[$0] == nil }!
        for (generation, file) in [(sealed, "shadow_forecasts.jsonl"), (sealed, "archive_manifest.json"),
                                   (active, "shadow_forecasts.jsonl"), (active, "archive_manifest.json")] {
            let path = root.appendingPathComponent(generation).appendingPathComponent(file)
            let original = try Data(contentsOf: path)
            var mutated = original
            mutated[mutated.startIndex + 5] ^= 0x01
            try mutated.write(to: path)
            XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root), "\(file) of \(generation == sealed ? "sealed" : "active")")
            try original.write(to: path)
        }
        let segmentPath = root.appendingPathComponent(sortedSegments(root)[0])
        let original = try Data(contentsOf: segmentPath)
        try Data(original.dropLast(2)).write(to: segmentPath)
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root))
        try original.write(to: segmentPath)
        try FileManager.default.removeItem(at: root.appendingPathComponent(sealed))
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .missingSealedGeneration(sealed))
        }
    }

    func testWarmPublicationDoesNotRecheckSealedPayloads() throws {
        // Documented boundary: warm publication trusts unchanged sealed segments;
        // sealed constituent edits are caught by verifyIntegrity or cold reconstruction.
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        try fill(2, root: root, writer: writer)
        let sealed = generationDirs(root)[0]
        let path = root.appendingPathComponent(sealed).appendingPathComponent("shadow_forecasts.jsonl")
        var data = try Data(contentsOf: path)
        data[data.startIndex + 5] ^= 0x01
        try data.write(to: path)
        XCTAssertNoThrow(try publish("warm", root: root, writer: writer))
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root))
        XCTAssertThrowsError(try publish("cold", root: root, writer: SyntheticShadowArchive.Writer(root: root, segmentSize: 2)))
    }

    func testSegmentSizeBoundEnforced() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try fill(2, root: root, writer: SyntheticShadowArchive.Writer(root: root, segmentSize: 2))
        XCTAssertThrowsError(try SyntheticShadowArchive.verifyIntegrity(root: root, maxSegmentSize: 1)) { error in
            XCTAssertEqual(error as? ArchiveIntegrityError, .segmentSizeOutOfBounds(index: 1, count: 2))
        }
    }

    func testSealingFailureReportsCommittedRecordAndRecovers() throws {
        let root = makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        _ = try publish("r0", root: root, writer: writer)
        struct InjectedStorageFailure: Error {}
        writer.sealFault = { throw InjectedStorageFailure() }
        var committedGeneration: String?
        XCTAssertThrowsError(try publish("r1", root: root, writer: writer)) { error in
            guard case let .recordCommittedSealingPending(_, generation, _)? = error as? ArchivePublicationError else {
                return XCTFail("expected recordCommittedSealingPending, got \(error)")
            }
            committedGeneration = generation
        }
        let generation = try XCTUnwrap(committedGeneration)
        XCTAssertTrue(generationDirs(root).contains(generation), "committed record is not deleted")
        XCTAssertEqual(segmentFiles(root).count, 0)
        XCTAssertEqual(try SyntheticShadowArchive.verifyIntegrity(root: root).generationCount, 2)
        // Identical replay of the committed record is accepted, not a conflict.
        writer.sealFault = nil
        XCTAssertNoThrow(try publish("r1", root: root, writer: writer))
        XCTAssertEqual(segmentFiles(root).count, 1, "pending sealing completes idempotently")
        XCTAssertEqual(try SyntheticShadowArchive.verifyIntegrity(root: root, expectedInventory: writer.inventory).status,
                       .verifiedAgainstIndependentInventory)
    }
}
