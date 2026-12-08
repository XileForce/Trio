import XCTest
@testable import AegisObservationalCore

final class ArchiveContractTests: XCTestCase {
    func testSHA256MatchesKnownVectors() {
        XCTAssertEqual(
            SHA256Digest.hex(Data()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        XCTAssertEqual(
            SHA256Digest.hex(Data("abc".utf8)),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
    }

    func testUTCArithmeticPreservesFractionAndLeapDay() throws {
        XCTAssertEqual(
            UTCTimestamp.addMinutes("2024-01-01T00:00:00.50Z", minutes: 5),
            "2024-01-01T00:05:00.50Z"
        )
        XCTAssertEqual(
            UTCTimestamp.addMinutes("2024-02-28T23:50:00Z", minutes: 20),
            "2024-02-29T00:10:00Z"
        )
        XCTAssertFalse(UTCTimestamp.validate("2024-01-01T00:00:00+00:00"))
        XCTAssertFalse(UTCTimestamp.validate("2024-13-01T00:00:00Z"))
    }

    func testArchiveRoundTripPreservesTimestampsPrecisionAndUnknowns() throws {
        let archive = try sampleArchive().sealed()
        let encoded = try archive.canonicalData()
        let decoded = try AegisArchiveV1.decodeValidated(from: encoded)
        XCTAssertEqual(decoded, archive)
        XCTAssertEqual(decoded.records[0].cgmHistory[1].timestampUTC, "2024-01-01T00:05:00.50Z")
        XCTAssertNil(decoded.records[0].cgmHistory[1].valueMgDl)
        XCTAssertEqual(decoded.records[0].cgmHistory[1].status, "missing")
        XCTAssertEqual(decoded.records[0].cgmHistory[0].valueMgDl, 101.5)
        XCTAssertEqual(decoded.sourceProvenance.deviceClass, "unknown-device")
        XCTAssertFalse(decoded.sourceProvenance.synthetic)
        XCTAssertEqual(decoded.records[0].nativeForecasts[0].scenario, "UAM")
        let text = String(decoding: encoded, as: UTF8.self)
        XCTAssertFalse(text.contains("mmol"))
        XCTAssertTrue(text.contains("2024-01-01T00:05:00.50Z"))
    }

    func testValidationRejectsCorruptionDuplicatesOrderUnitsAndCommands() throws {
        var tampered = try sampleArchive().sealed()
        tampered.records[0].cgmHistory[0].valueMgDl = 140
        XCTAssertThrowsError(try tampered.validate()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .integrityMismatch)
        }

        var duplicate = sampleArchive()
        duplicate.records.append(duplicate.records[0])
        XCTAssertThrowsError(try duplicate.sealed()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .duplicate("record_id"))
        }

        var reversed = sampleArchive()
        reversed.records[0].cgmHistory = [
            reversed.records[0].cgmHistory[1],
            reversed.records[0].cgmHistory[0],
        ]
        XCTAssertThrowsError(try reversed.sealed()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .chronological("cgm"))
        }

        var unknownValue = sampleArchive()
        unknownValue.records[0].cgmHistory[1].status = "unknown"
        unknownValue.records[0].cgmHistory[1].valueMgDl = 0
        XCTAssertThrowsError(try unknownValue.sealed()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .unknownValue("cgm_status_carries_value"))
        }

        var shifted = sampleArchive()
        shifted.createdAtUTC = "2024-01-01T00:00:00+00:00"
        XCTAssertThrowsError(try shifted.sealed()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .malformed("created_at_utc"))
        }

        XCTAssertThrowsError(try AegisArchiveV1.decodeValidated(from: Data(#"{"bolus":1}"#.utf8))) { error in
            XCTAssertEqual(error as? ArchiveContractError, .treatmentCommand("bolus"))
        }
        XCTAssertThrowsError(try AegisArchiveV1.decodeValidated(from: Data(#"{"unit":"mmol/L"}"#.utf8))) { error in
            XCTAssertEqual(error as? ArchiveContractError, .unit("mmol/L"))
        }

        var future = try sampleArchive().sealed()
        future.schemaVersion = "aegis.archive.v2"
        XCTAssertThrowsError(try future.validate()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .unsupportedSchema("aegis.archive.v2"))
        }

        var assumed = sampleArchive()
        assumed.records[0].nativeForecasts[0].available = true
        assumed.records[0].nativeForecasts[0].stepMinutes = nil
        XCTAssertThrowsError(try assumed.sealed()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .missingness("step_minutes"))
        }
    }

    private func sampleArchive() -> AegisArchiveV1 {
        let cgm = [
            ArchiveGlucosePoint(timestampUTC: "2024-01-01T00:00:00.50Z", valueMgDl: 101.5, status: "ok"),
            ArchiveGlucosePoint(timestampUTC: "2024-01-01T00:05:00.50Z", valueMgDl: nil, status: "missing"),
        ]
        let native = ArchiveNativeForecast(
            forecastID: "native-1",
            scenario: "UAM",
            originTimestampUTC: "2024-01-01T00:00:00.50Z",
            stepMinutes: nil,
            valuesMgDl: [],
            available: false,
            metadata: ["availability": "unavailable"]
        )
        let experimental = ArchiveExperimentalForecast(
            modelID: "ridge-fixture",
            artifactVersion: "aegis.lightweight_model.v1",
            featureContractVersion: "cgm.v1",
            originTimestampUTC: "2024-01-01T00:00:00.50Z",
            generatedAtUTC: "2024-01-01T00:00:01Z",
            stepMinutes: nil,
            pointMgDl: [],
            eligible: false,
            abstentionReason: "fixture",
            resourceMetrics: ["resident_memory_bytes": "unknown"]
        )
        let record = ArchiveRecord(
            recordID: "record-1",
            originTimestampUTC: "2024-01-01T00:00:00.50Z",
            availabilityTimestampUTC: "2024-01-01T00:00:02Z",
            cgmHistory: cgm,
            nativeForecasts: [native],
            experimentalForecasts: [experimental]
        )
        let outcome = MaturedOutcome(
            outcomeID: "outcome-1",
            recordID: "record-1",
            linkedAtUTC: "2024-01-01T01:00:00Z",
            observations: [
                MaturedObservation(timestampUTC: "2024-01-01T00:30:00Z", valueMgDl: 110.5, status: "ok"),
            ],
            maturityStatus: "mature",
            treatmentRegimeProvenance: ["controller": "archived-label"]
        )
        return AegisArchiveV1(
            archiveID: "archive-1",
            createdAtUTC: "2024-01-02T00:00:00Z",
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "test",
                controllerVersion: "test",
                deviceClass: "unknown-device",
                synthetic: false
            ),
            records: [record],
            maturedOutcomes: [outcome]
        )
    }
}
