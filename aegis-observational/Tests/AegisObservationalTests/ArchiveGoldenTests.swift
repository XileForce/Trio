import XCTest
@testable import AegisObservationalCore

final class ArchiveGoldenTests: XCTestCase {
    func testPythonArchiveDecodesValidatesAndRoundTrips() throws {
        let data = try Data(contentsOf: fixture("synthetic_archive_v1.json"))
        let decoded = try AegisArchiveV1.decodeValidated(from: data)
        XCTAssertEqual(decoded.schemaVersion, AegisArchiveV1.schema)
        XCTAssertEqual(decoded.archiveID, "synthetic-archive-v1")
        XCTAssertEqual(decoded.createdAtUTC, "2020-01-01T00:00:00Z")
        XCTAssertEqual(decoded.sourceProvenance.synthetic, true)
        XCTAssertEqual(
            decoded.shadowPredictionMeaning,
            "paired_alternative_forecast_under_trio_policy_not_counterfactual"
        )
        XCTAssertEqual(decoded.records.count, 48)
        XCTAssertEqual(decoded.maturedOutcomes.count, 48)
        XCTAssertTrue(decoded.revisions.isEmpty)
        XCTAssertEqual(
            UTCTimestamp.fromUnixSeconds(1_577_836_800),
            "2020-01-01T00:00:00Z"
        )
        XCTAssertEqual(decoded.records[0].originTimestampUTC, "2020-01-01T00:00:00Z")
        XCTAssertEqual(decoded.records[0].cgmHistory[0].valueMgDl, 114)
        XCTAssertEqual(decoded.records[0].cgmHistory[0].status, "ok")
        XCTAssertEqual(decoded.records[0].nativeForecasts[0].scenario, "trio_iob")
        XCTAssertEqual(decoded.records[0].experimentalForecasts[0].modelID, "synthetic_persistence")
        XCTAssertEqual(decoded.records[0].experimentalForecasts[0].resourceMetrics["elapsed_ms"], "0")
        XCTAssertEqual(decoded.maturedOutcomes[0].maturityStatus, "matured")
        XCTAssertEqual(decoded.maturedOutcomes[0].treatmentRegimeLabel, "synthetic_policy")
        XCTAssertEqual(decoded.maturedOutcomes[0].recordID, decoded.records[0].recordID)

        let sealed = try decoded.sealed()
        let encoded = try sealed.canonicalData()
        let roundTrip = try AegisArchiveV1.decodeValidated(from: encoded)
        XCTAssertEqual(roundTrip.records, sealed.records)
        XCTAssertEqual(roundTrip.maturedOutcomes, sealed.maturedOutcomes)
        XCTAssertEqual(roundTrip.revisions, sealed.revisions)
        XCTAssertEqual(roundTrip.sourceProvenance, sealed.sourceProvenance)
        XCTAssertEqual(roundTrip.shadowPredictionMeaning, sealed.shadowPredictionMeaning)
        XCTAssertEqual(roundTrip.integritySHA256, sealed.integritySHA256)
        XCTAssertEqual(roundTrip, sealed)
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }
}
