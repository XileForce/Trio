import XCTest
@testable import AegisObservationalCore

final class ObservationalStudyProtocolTests: XCTestCase {
    func testSyntheticArchiveCompletesTheRetrospectiveWorkflow() throws {
        let bytes = try Data(contentsOf: fixture("observational_study_synthetic_v1.json"))
        let document = try ObservationalStudyAnalysis.decode(bytes)
        XCTAssertEqual(
            document.records[0].forecastSha256,
            ObservationalStudyAnalysis.forecastSHA256(document.records[0])
        )
        XCTAssertEqual(
            document.frozenArtifacts[0].artifactSha256,
            ObservationalStudyAnalysis.identitySHA256(document.frozenArtifacts[0])
        )
        let report = ObservationalStudyAnalysis.analyze(document, archiveBytes: bytes.count)
        XCTAssertFalse(report.stopped)
        XCTAssertNil(report.stopReason)
        XCTAssertTrue(report.offlineReadOnly)
        XCTAssertFalse(report.liveObserverConnected)
        XCTAssertFalse(report.treatmentInfluenceRequested)
        XCTAssertFalse(report.dosingAdviceEmitted)
        XCTAssertFalse(report.personalUseAuthorized)
        XCTAssertFalse(report.mayDisplayAsPersonalEvidence)
        XCTAssertTrue(report.syntheticDemonstration)
        XCTAssertTrue(report.independentReviewSatisfied)
        XCTAssertFalse(report.originalForecastsRewritten)
        XCTAssertFalse(report.scenariosBlended)
        XCTAssertFalse(report.nativeScenariosPooled)
        XCTAssertTrue(report.observationalVersusCounterfactualSeparated)
        XCTAssertEqual(report.recordsConsidered, 5)
        XCTAssertEqual(report.counterfactualRecordsExcluded, 1)
        XCTAssertEqual(report.immatureOutcomes, 1)
        XCTAssertEqual(report.missingOutcomes, 1)
        XCTAssertEqual(report.insufficientContextRecords, 1)
        XCTAssertEqual(report.missingChannelSteps, 1252)
        XCTAssertTrue(report.sleepChannelZeroCoverage)
        XCTAssertEqual(report.scoredNativePairs, 6)
        XCTAssertEqual(report.scoredModelPairs, 4)

        let iob = try XCTUnwrap(report.scenarios.first { $0.scenario == "IOB" })
        XCTAssertEqual(iob.scoredPairs, 4)
        XCTAssertEqual(iob.absoluteErrorSum, 10)
        XCTAssertEqual(iob.maeMgDl, 2.5)
        XCTAssertEqual(iob.available, 4)
        let cob = try XCTUnwrap(report.scenarios.first { $0.scenario == "COB" })
        XCTAssertEqual(cob.scoredPairs, 2)
        XCTAssertEqual(cob.absoluteErrorSum, 19)
        XCTAssertEqual(cob.maeMgDl, 9.5)
        XCTAssertEqual(cob.available, 1)
        XCTAssertEqual(cob.unavailable, 3)
        let uam = try XCTUnwrap(report.scenarios.first { $0.scenario == "UAM" })
        XCTAssertEqual(uam.scoredPairs, 0)
        XCTAssertNil(uam.maeMgDl)
        XCTAssertEqual(uam.unavailable, 4)
        let zt = try XCTUnwrap(report.scenarios.first { $0.scenario == "ZT" })
        XCTAssertEqual(zt.scoredPairs, 0)
        XCTAssertEqual(zt.expired, 1)
        XCTAssertEqual(zt.unavailable, 3)
        XCTAssertEqual(report.scenarios.map(\.scenario), ["IOB", "COB", "UAM", "ZT"])

        let lightgbm = try XCTUnwrap(report.models.first { $0.modelId == "frozen-contextual-lgb" })
        XCTAssertEqual(lightgbm.scoredPairs, 2)
        XCTAssertEqual(lightgbm.maeMgDl, 5)
        let lstm = try XCTUnwrap(report.models.first { $0.modelId == "frozen-contextual-lstm" })
        XCTAssertEqual(lstm.artifactVersion, "context288-synthetic-v1")
        XCTAssertEqual(lstm.scoredPairs, 2)
        XCTAssertEqual(lstm.absoluteErrorSum, 20)
        XCTAssertEqual(lstm.maeMgDl, 10)
        XCTAssertEqual(report.models.map(\.modelId), [
            "frozen-contextual-lgb", "frozen-contextual-lstm",
        ])
    }

    func testStoppingCriteriaBlockScoring() throws {
        let bytes = try Data(contentsOf: fixture("observational_study_synthetic_v1.json"))
        var document = try ObservationalStudyAnalysis.decode(bytes)
        let original = document

        document.researchConsent = "withdrawn"
        XCTAssertEqual(stopped(document, bytes: bytes.count), "consent_not_granted")
        document = original

        document.shadowPredictionMeaning = "counterfactual_treatment_effect"
        XCTAssertEqual(stopped(document, bytes: bytes.count), "framing")
        document = original

        document.containsPhi = true
        XCTAssertEqual(stopped(document, bytes: bytes.count), "privacy")
        document = original

        document.synthetic = false
        document.notPersonalHealthData = false
        document.independentReview = nil
        XCTAssertEqual(stopped(document, bytes: bytes.count), "independent_review_required")
        document = original

        document.resourceLimits.maxRecords = 1
        XCTAssertEqual(stopped(document, bytes: bytes.count), "resource_limit")
        document = original

        document.liveObserverConnected = true
        XCTAssertEqual(stopped(document, bytes: bytes.count), "live_observer_connected")
        document = original

        document.treatmentInfluenceRequested = true
        XCTAssertEqual(stopped(document, bytes: bytes.count), "treatment_influence_requested")
        document = original

        document.retention.personalExportAllowed = true
        XCTAssertEqual(stopped(document, bytes: bytes.count), "retention_policy")
        document = original

        document.selectedLstmContract.contextSteps = 144
        XCTAssertEqual(stopped(document, bytes: bytes.count), "export_contract")
        document = original

        document.records[0].nativeForecasts[0].valuesMgDl = [1, 1]
        XCTAssertEqual(stopped(document, bytes: bytes.count), "forecast_mutated")
        document = original

        document.records[0].experimentalForecasts[0].artifactSha256 = "not-the-frozen-identity"
        XCTAssertEqual(stopped(document, bytes: bytes.count), "artifact_identity_mismatch")
        document = original

        document.synthetic = false
        document.notPersonalHealthData = false
        let reviewed = ObservationalStudyAnalysis.analyze(document, archiveBytes: bytes.count)
        XCTAssertFalse(reviewed.stopped)
        XCTAssertTrue(reviewed.independentReviewSatisfied)
        XCTAssertFalse(reviewed.personalUseAuthorized)
        XCTAssertTrue(reviewed.mayDisplayAsPersonalEvidence)
        XCTAssertFalse(reviewed.syntheticDemonstration)
        XCTAssertEqual(reviewed.scoredNativePairs, 6)
    }

    private func stopped(_ document: ObservationalStudyDocument, bytes: Int) -> String? {
        let report = ObservationalStudyAnalysis.analyze(document, archiveBytes: bytes)
        XCTAssertTrue(report.stopped)
        XCTAssertEqual(report.scoredNativePairs, 0)
        XCTAssertEqual(report.scoredModelPairs, 0)
        XCTAssertEqual(report.recordsConsidered, 0)
        XCTAssertFalse(report.dosingAdviceEmitted)
        return report.stopReason
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }
}
