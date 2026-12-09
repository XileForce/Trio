import XCTest
@testable import AegisObservationalCore

final class EvidenceContractTests: XCTestCase {
    func testProspectiveMechanics() throws { try expect("prospective_mechanics") }
    func testPostFreezeReplayIsNotProspective() throws { try expect("post_freeze_replay") }
    func testHistoricalReplay() throws { try expect("historical_replay") }
    func testMissingOutcomeIsRetained() throws { try expect("missing_outcome") }
    func testPartialOutcomeScoresOnlyMatureCells() throws { try expect("partial_outcome") }
    func testIdenticalDuplicateIsDeduped() throws { try expect("identical_duplicate") }
    func testConflictingDuplicateIsQuarantined() throws { try expect("conflicting_duplicate") }
    func testExpiredForecastIsNotScored() throws { try expect("expired_forecast") }
    func testAbstentionIsExcluded() throws { try expect("abstention") }
    func testBadIdentityIsRejected() throws { try expect("bad_identity") }
    func testBadTimeOrderIsRejected() throws { try expect("bad_time_order") }
    func testInconsistentHorizonsAreRejected() throws { try expect("inconsistent_horizons") }
    func testCorruptedIntervalsAreRejected() throws { try expect("corrupted_intervals") }
    func testConsentWithdrawalStopsScoring() throws { try expect("consent_withdrawal") }
    func testResourceLimitsStopScoring() throws { try expect("resource_limits") }
    func testContext144StaysRejected() throws { try expect("rejected_context_144") }
    func testStudyIsNotStarted() throws { try expect("study_not_authorized") }

    func testContractConstantsStayOnTheSelectedLSTM() {
        XCTAssertEqual(EvidenceContract.contextSteps, 288)
        XCTAssertEqual(EvidenceContract.rejectedContext, 144)
        XCTAssertEqual(EvidenceContract.channels, 19)
        XCTAssertEqual(EvidenceContract.observationMasks, 19)
        XCTAssertEqual(EvidenceContract.packedWidth, 38)
        XCTAssertEqual(EvidenceContract.horizonSteps, 48)
        XCTAssertEqual(EvidenceContract.parameters, 31177)
        XCTAssertEqual(EvidenceContract.architecture, "lstm_typed_step_v1")
        XCTAssertNotEqual(EvidenceContract.contextSteps, EvidenceContract.rejectedContext)
    }

    private func expect(_ name: String) throws {
        let bytes = try Data(contentsOf: fixture("evidence_contract_cases_v1.json"))
        let root = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        XCTAssertEqual(root["gate_1c_pass"] as? Bool, false)
        XCTAssertEqual(root["personal_evidence"] as? Bool, false)
        let cases = try XCTUnwrap(root["cases"] as? [[String: Any]])
        let match = try XCTUnwrap(cases.first { $0["name"] as? String == name })
        let archive = try XCTUnwrap(match["archive"] as? [String: Any])
        let submitted = try XCTUnwrap(match["submitted_bytes"] as? Int)
        let expected = try XCTUnwrap(match["expected"] as? [String: Any])
        let report = EvidenceContract.evaluate(archive: archive, archiveBytes: submitted)
        XCTAssertFalse(report.gate1CPass)
        XCTAssertEqual(report.prospectiveEvidence, EvidenceContract.pending)
        XCTAssertFalse(report.studyStarted)
        XCTAssertFalse(report.syntheticIsPersonalEvidence)
        XCTAssertFalse(report.mayDisplayAsPersonalEvidence)
        XCTAssertFalse(report.personalUseAuthorized)
        XCTAssertEqual(report.phoneExport, "NOT_PERFORMED")
        let differences = report.differences(from: expected)
        XCTAssertEqual(differences, [], "\(name) differed on \(differences)")
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }
}
