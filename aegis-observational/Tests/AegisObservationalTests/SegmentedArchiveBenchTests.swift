import Foundation
import XCTest
@testable import AegisObservationalCore

/// Env-gated long-duration scalability measurement. Populations are prepared
/// externally by scripts/generate_archive_population.py so that population
/// cost does not pass through the measured publication path.
final class SegmentedArchiveBenchTests: XCTestCase {
    func testLongDurationScalability() throws {
        guard let base = ProcessInfo.processInfo.environment["AEGIS_PHASE134_SEGMENT_BENCH"] else { return }
        let root = URL(fileURLWithPath: base, isDirectory: true)
        var report: [String: Any] = [:]
        for count in [128, 512, 1024, 2048, 8064] {
            let population = root.appendingPathComponent("pop\(count)")
            guard FileManager.default.fileExists(atPath: population.path) else {
                report["\(count)"] = "population missing"
                continue
            }
            // Cold reconstruction: fresh writer over unsealed population.
            let coldStart = ContinuousClock.now
            let cold = SyntheticShadowArchive.Writer(root: population)
            _ = try SyntheticShadowArchive.publish(record: ["record_id": "cold-probe", "evidence_classification": "synthetic_fixture"],
                                                   id: "cold-probe", root: population, writer: cold)
            let coldMs = OfflineResearchVerification.elapsed(coldStart)
            // Warm publication latency: 11 samples.
            var samples: [Double] = []
            var sealingSamples: [Double] = []
            var slowest: (Double, [String: Double]) = (0, [:])
            let rebuildsBeforeWarm = cold.rebuilds
            for i in 0..<12 {
                var stages: [String: Double] = [:]
                let tick = ContinuousClock.now
                _ = try SyntheticShadowArchive.publish(record: ["record_id": "warm-\(count)-\(i)", "evidence_classification": "synthetic_fixture"],
                                                       id: "warm-\(count)-\(i)", root: population, writer: cold,
                                                       profile: { stages[$0, default: 0] += $1 })
                if i > 0 {
                    samples.append(OfflineResearchVerification.elapsed(tick))
                    sealingSamples.append(stages["sealing", default: 0])
                    let sample = OfflineResearchVerification.elapsed(tick)
                    if sample > slowest.0 { slowest = (sample, stages) }
                }
            }
            samples.sort()
            sealingSamples.sort()
            let median = samples[samples.count / 2]
            let p95 = samples[Int(ceil(0.95 * Double(samples.count))) - 1]
            report["\(count)"] = [
                "cold_reconstruction_ms": coldMs,
                "publish_median_ms": median,
                "publish_p95_ms": p95,
                "sealing_median_ms": sealingSamples[sealingSamples.count / 2],
                "sealing_max_ms": sealingSamples.last ?? 0,
                "segments": cold.seals,
                "warm_rebuilds": cold.rebuilds - rebuildsBeforeWarm,
                "slowest_sample_stages": slowest.1,
                "sealed_generations": cold.sealedGenerationCount,
                "cache_payload_bytes": cold.estimatedCachePayloadBytes,
                "rss_bytes": OfflineResearchVerification.memory()["current_rss_bytes", default: 0],
            ]
        }
        let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .prettyPrinted])
        try data.write(to: root.appendingPathComponent("segment-bench-results.json"))
        print("SEGMENT_BENCH \(String(decoding: data, as: UTF8.self))")
    }

    private func withAutoreleasePool<T>(_ body: () throws -> T) rethrows -> T {
        #if canImport(ObjectiveC)
        return try autoreleasepool(invoking: body)
        #else
        return try body()
        #endif
    }

    /// Fresh-process memory isolation: one population per process
    /// (AEGIS_PHASE134A_MEMORY_POP=<population dir>).
    func testFreshProcessArchiveMemory() throws {
        guard let path = ProcessInfo.processInfo.environment["AEGIS_PHASE134A_MEMORY_POP"] else { return }
        let root = URL(fileURLWithPath: path, isDirectory: true)
        func rss() -> UInt64 { OfflineResearchVerification.memory()["current_rss_bytes", default: 0] }
        func peak() -> UInt64 { OfflineResearchVerification.memory()["peak_rss_bytes", default: 0] }
        var report: [String: Any] = ["initial_rss_bytes": rss(), "initial_peak_rss_bytes": peak()]
        var writerSlot: SyntheticShadowArchive.Writer? = SyntheticShadowArchive.Writer(root: root)
        unowned let writer = writerSlot!
        let start = ContinuousClock.now
        try withAutoreleasePool {
            _ = try SyntheticShadowArchive.publish(record: ["record_id": "mem-cold", "evidence_classification": "synthetic_fixture"],
                                                   id: "mem-cold", root: root, writer: writer)
        }
        report["reconstruction_ms"] = OfflineResearchVerification.elapsed(start)
        report["post_reconstruction_rss_bytes"] = rss()
        #if canImport(Darwin)
        malloc_zone_pressure_relief(nil, 0)
        #endif
        report["post_reconstruction_after_allocator_relief_rss_bytes"] = rss()
        for i in 0..<11 {
            try withAutoreleasePool {
                _ = try SyntheticShadowArchive.publish(record: ["record_id": "mem-warm-\(i)", "evidence_classification": "synthetic_fixture"],
                                                       id: "mem-warm-\(i)", root: root, writer: writer)
            }
        }
        report["warm_rss_bytes"] = rss()
        report["peak_rss_bytes"] = peak()
        report["active_working_set_generations"] = writer.cacheEntries
        report["sealed_generations"] = writer.sealedGenerationCount
        report["retained_cache_payload_bytes"] = writer.estimatedCachePayloadBytes
        writerSlot = nil
        #if canImport(Darwin)
        malloc_zone_pressure_relief(nil, 0)
        #endif
        report["after_writer_release_rss_bytes"] = rss()
        let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
        print("MEMORY_134A \(String(decoding: data, as: UTF8.self))")
    }

    /// Writes the compact Swift-authored segmented fixture used by the Python
    /// verifier tests (AEGIS_PHASE134A_SEGMENT_FIXTURE=<dir with 4 Python-written generations>).
    func testWriteCompactSegmentFixture() throws {
        guard let path = ProcessInfo.processInfo.environment["AEGIS_PHASE134A_SEGMENT_FIXTURE"] else { return }
        let root = URL(fileURLWithPath: path, isDirectory: true)
        let template = try FileManager.default.contentsOfDirectory(atPath: root.path).filter { UUID(uuidString: $0) != nil }.sorted()[0]
        let payload = try Data(contentsOf: root.appendingPathComponent(template).appendingPathComponent("shadow_forecasts.jsonl"))
        var record = try JSONSerialization.jsonObject(with: payload) as! [String: Any]
        let writer = SyntheticShadowArchive.Writer(root: root, segmentSize: 2)
        for id in ["swift-record-0", "swift-record-0", "swift-record-1"] {
            record["record_id"] = id
            _ = try SyntheticShadowArchive.publish(record: record, id: id, root: root, writer: writer)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(writer.inventory).write(to: root.appendingPathComponent("expected_inventory.json"))
    }
}
