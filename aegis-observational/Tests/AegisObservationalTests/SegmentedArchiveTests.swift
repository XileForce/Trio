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
}
