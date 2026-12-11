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
}
