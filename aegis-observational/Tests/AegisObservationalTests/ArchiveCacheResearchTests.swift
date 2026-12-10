import Foundation
import XCTest
@testable import AegisObservationalCore

final class ArchiveCacheResearchTests: XCTestCase {
    func testVerifiedRestartReplayExternalChangesAndCorruption() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = SyntheticShadowArchive.Writer(root: root)
        let first = try publish("first", root: root, writer: writer)
        let snapshot = try XCTUnwrap(FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).first)
        let payload = snapshot.appendingPathComponent("shadow_forecasts.jsonl")
        let manifest = snapshot.appendingPathComponent("archive_manifest.json")
        let original = try Data(contentsOf: payload)
        let manifestBytes = try Data(contentsOf: manifest)
        XCTAssertEqual(try publish("first", root: root, writer: writer), first)
        XCTAssertThrowsError(try publish("first", value: 2, root: root, writer: writer))
        XCTAssertEqual(try Data(contentsOf: payload), original)
        XCTAssertEqual(try Data(contentsOf: manifest), manifestBytes)

        let restarted = SyntheticShadowArchive.Writer(root: root)
        XCTAssertThrowsError(try publish("first", value: 2, root: root, writer: restarted))
        XCTAssertEqual(restarted.rebuilds, 1)
        _ = try publish("external", root: root, writer: nil)
        XCTAssertThrowsError(try publish("external", value: 2, root: root, writer: restarted))
        XCTAssertEqual(restarted.rebuilds, 2)
        try Data("{}".utf8).write(to: manifest, options: .atomic)
        XCTAssertThrowsError(try publish("new", root: root, writer: restarted))
        try manifestBytes.write(to: manifest, options: .atomic)
        try Data("corrupted\n".utf8).write(to: payload)
        XCTAssertThrowsError(try publish("new", root: root, writer: restarted))
        try original.write(to: payload, options: .atomic)
        XCTAssertNoThrow(try publish("new", root: root, writer: restarted))
        try FileManager.default.removeItem(at: snapshot)
        #if canImport(Darwin)
        XCTAssertThrowsError(try publish("first", value: 2, root: root, writer: restarted))
        #endif
    }

    func testBoundedFallbackAndCancellationBeforePublication() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let bounded = SyntheticShadowArchive.Writer(root: root, cacheLimit: 1)
        _ = try publish("one", root: root, writer: bounded)
        _ = try publish("two", root: root, writer: bounded)
        XCTAssertLessThanOrEqual(bounded.cacheEntries, 1)
        XCTAssertThrowsError(try publish("one", value: 2, root: root, writer: bounded))
        let result = await Task.detached {
            let writer = SyntheticShadowArchive.Writer(root: root)
            do {
                _ = try SyntheticShadowArchive.publish(record: ["record_id": "cancel"], id: "cancel", root: root,
                    writer: writer, beforeCommit: { withUnsafeCurrentTask { $0?.cancel() } })
                return false
            } catch is CancellationError { return true }
            catch { return false }
        }.value
        XCTAssertTrue(result)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path).count, 2)
    }

    func testOptionalPublicationProfile() throws {
        guard let path = ProcessInfo.processInfo.environment["AEGIS_PHASE132_ARCHIVES"] else { return }
        let base = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: false)
        var result: [String: [String: Double]] = [:]
        for count in [0, 16, 64, 128, 512] {
            let root = base.appendingPathComponent(String(count))
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
            let initial = SyntheticShadowArchive.Writer(root: root)
            for i in 0..<count { _ = try publish("fixture_\(i)", root: root, writer: initial) }
            let writer = SyntheticShadowArchive.Writer(root: root)
            var rebuild: [String: Double] = [:]
            let rss = OfflineResearchVerification.memory()["current_rss_bytes", default: 0]
            if count > 0 {
                XCTAssertThrowsError(try SyntheticShadowArchive.publish(record: body("fixture_0", 2), id: "fixture_0",
                    root: root, writer: writer, profile: { rebuild[$0, default: 0] += $1 }))
            }
            let rssAfter = OfflineResearchVerification.memory()["current_rss_bytes", default: 0]
            result["rebuild_\(count)"] = rebuild.merging([
                "retained_cache_payload_bytes": Double(writer.estimatedCachePayloadBytes),
                "rss_delta_bytes": Double(rssAfter) - Double(rss),
            ]) { _, new in new }
            let names = Set(try FileManager.default.contentsOfDirectory(atPath: root.path))
            for cached in [false, true] {
                var byStage: [String: [Double]] = [:]
                for i in 0..<12 {
                    let warmWriter = SyntheticShadowArchive.Writer(root: root)
                    if cached, count > 0 {
                        // A rejected conflict primes the cache without publishing or changing the measured inventory.
                        XCTAssertThrowsError(try publish("fixture_0", value: 2, root: root, writer: warmWriter))
                    }
                    var stages: [String: Double] = [:]
                    let tick = ContinuousClock.now
                    _ = try SyntheticShadowArchive.publish(record: body("probe"), id: "probe", root: root,
                        writer: cached ? warmWriter : nil, profile: { stages[$0, default: 0] += $1 })
                    stages["total"] = OfflineResearchVerification.elapsed(tick)
                    if i > 0 { for (key, time) in stages { byStage[key, default: []].append(time) } }
                    let new = try FileManager.default.contentsOfDirectory(atPath: root.path).filter { !names.contains($0) }
                    XCTAssertEqual(new.count, 1)
                    for entry in new { try FileManager.default.removeItem(at: root.appendingPathComponent(entry)) }
                }
                var summary: [String: Double] = [:]
                for (key, values) in byStage {
                    let ordered = values.sorted()
                    summary[key + "_median"] = ordered[ordered.count / 2]
                    summary[key + "_p95"] = ordered[Int(ceil(0.95 * Double(ordered.count))) - 1]
                }
                result["\(cached ? "cached" : "legacy")_\(count)"] = summary
            }
        }
        print("PHASE132_ARCHIVE \(String(decoding: try JSONEncoder().encode(result), as: UTF8.self))")
    }

    private func body(_ id: String, _ value: Int = 1) -> [String: Any] {
        ["record_id": id, "evidence_classification": "synthetic_fixture", "probe": value]
    }

    private func publish(_ id: String, value: Int = 1, root: URL, writer: SyntheticShadowArchive.Writer?) throws -> String {
        try SyntheticShadowArchive.publish(record: body(id, value), id: id, root: root, writer: writer)
    }
}
