import XCTest
@testable import AegisObservationalCore

final class MultiEpochArchiveTests: XCTestCase {
    func testMultiEpochOfflineFeedbackKeepsForecastsOutcomesVersionsAndPeriodsDistinct() throws {
        let epochs = try makeEpochs()
        let januaryForecasts = try epochs[0].storedForecasts.canonicalData()
        let directory = try makeTempDir()
        let januaryURL = directory.appendingPathComponent("training-2024-01-forecasts.json")
        try januaryForecasts.write(to: januaryURL, options: [.atomic])

        let state = try MultiEpochRetrospectiveState.validate(epochs)
        try epochs[0].withLinkedOutcomes.canonicalData().write(
            to: directory.appendingPathComponent("training-2024-01-matured.json"),
            options: [.atomic]
        )
        try epochs[1].storedForecasts.canonicalData().write(
            to: directory.appendingPathComponent("training-2024-02-forecasts.json"),
            options: [.atomic]
        )
        try epochs[2].withLinkedOutcomes.canonicalData().write(
            to: directory.appendingPathComponent("independent-eval-2024-06-matured.json"),
            options: [.atomic]
        )
        let reread = try Data(contentsOf: januaryURL)
        XCTAssertEqual(reread, januaryForecasts)

        XCTAssertEqual(state.epochs.map(\.epochID), [
            "training-2024-01",
            "training-2024-02",
            "independent-eval-2024-06",
        ])
        XCTAssertEqual(state.epochs.map(\.role), [.training, .training, .independentEvaluation])
        XCTAssertTrue(state.offlineReadOnly)
        XCTAssertFalse(state.liveOverlayAuthorized)
        XCTAssertFalse(state.dosingAdviceAuthorized)
        XCTAssertFalse(state.readsLiveObserver)
        XCTAssertFalse(state.activeDeviceInstallationAuthorized)
        XCTAssertFalse(state.poolsEvidenceAcrossEpochs)
        XCTAssertTrue(state.periodsDisjoint)
        XCTAssertTrue(state.forecastsImmutable)
        XCTAssertTrue(state.outcomesLinkedSeparately)
        XCTAssertTrue(state.modelVersionsIsolated)
        XCTAssertTrue(state.revisionsDoNotDuplicateEvidence)
        XCTAssertTrue(state.framingIsNonCounterfactual)
        XCTAssertEqual(state.epochs.map(\.framing), Array(repeating: MultiEpochRetrospectiveState.requiredFraming, count: 3))
        XCTAssertTrue(state.epochs.allSatisfy { $0.forecastRecordSHA256 == $0.linkedRecordSHA256 && $0.offlineReadOnly })
        XCTAssertEqual(
            UTCTimestamp.compare(state.epochs[1].periodEndUTC, state.epochs[2].periodStartUTC),
            .orderedAscending
        )

        let january = state.epochs[0]
        XCTAssertEqual(january.completedOutcomeIDs, ["jan-winner"])
        XCTAssertEqual(january.excludedRevisionOutcomeIDs, ["jan-loser", "jan-retracted"])
        XCTAssertEqual(january.completedObservationCount, 2)
        XCTAssertEqual(january.comparedPairs, 2)
        XCTAssertEqual(january.chart.errorSummary.matchedPairs, 2)
        XCTAssertEqual(january.chart.errorSummary.maeMgDl, 5)
        XCTAssertEqual(january.chart.errorSummary.rmseMgDl, (50.0).squareRoot())
        XCTAssertEqual(
            january.chart.curves.first { $0.kind == "aegis_point" }?.points.map(\.timestampUTC),
            ["2024-01-03T12:05:00Z", "2024-01-03T12:10:00Z"]
        )
        XCTAssertEqual(
            january.chart.curves.first { $0.kind == "aegis_point" }?.timestampSource,
            .trajectoryTiming
        )
        XCTAssertEqual(
            january.chart.curves.first { $0.kind == "matured" }?.points.map(\.valueMgDl),
            [100, 100]
        )
        XCTAssertEqual(january.chart.curves.first { $0.scenario == "IOB" }?.timestampSource, .trajectoryTiming)
        XCTAssertFalse(january.chart.dosingAdviceAuthorized)
        XCTAssertEqual(january.dashboard.rows.count, 1)
        XCTAssertEqual(january.dashboard.rows[0].versionKey.artifactVersionOrHash, "train-v1")
        XCTAssertEqual(january.dashboard.rows[0].versionKey.evaluationProtocol, "training")
        XCTAssertEqual(january.dashboard.rows[0].horizons.map(\.horizonMinutes), [5, 10])
        XCTAssertEqual(january.dashboard.rows[0].horizons.map(\.maeMgDl), [0, 10])
        XCTAssertEqual(january.dashboard.rows[0].horizons.map(\.comparedPairs), [1, 1])
        XCTAssertTrue(january.dashboard.offlineReadOnly)
        XCTAssertFalse(january.dashboard.configuresMLHyperparameters)

        let february = state.epochs[1]
        XCTAssertEqual(february.chart.errorSummary.maeMgDl, 10)
        XCTAssertEqual(february.comparedPairs, 1)
        XCTAssertEqual(february.dashboard.rows[0].versionKey, january.dashboard.rows[0].versionKey)
        XCTAssertEqual(february.excludedRevisionOutcomeIDs, [])

        let evaluation = state.epochs[2]
        XCTAssertEqual(evaluation.chart.errorSummary.maeMgDl, 30)
        XCTAssertEqual(evaluation.chart.errorSummary.matchedPairs, 2)
        XCTAssertEqual(evaluation.dashboard.rows.map(\.versionKey.artifactVersionOrHash), ["eval-v2", "ridge-v1"])
        XCTAssertEqual(evaluation.dashboard.rows.map(\.versionKey.evaluationProtocol), [
            "independent_evaluation",
            "independent_evaluation",
        ])
        XCTAssertEqual(evaluation.dashboard.rows.map(\.horizons.first?.maeMgDl), [30, 0])
        XCTAssertEqual(evaluation.comparedPairs, 4)
        XCTAssertTrue(Set(january.dashboard.rows.map(\.versionKey)).isDisjoint(with: Set(evaluation.dashboard.rows.map(\.versionKey))))

        var pooled = epochs[0].withLinkedOutcomes
        pooled.records.append(contentsOf: epochs[1].withLinkedOutcomes.records)
        pooled.maturedOutcomes.append(contentsOf: epochs[1].withLinkedOutcomes.maturedOutcomes)
        let pooledDashboard = HistoricalPerformanceDashboard.build(archive: pooled)
        XCTAssertEqual(pooledDashboard.rows.count, 1)
        XCTAssertEqual(pooledDashboard.rows[0].horizons.reduce(0) { $0 + $1.comparedPairs }, 3)
        XCTAssertNotEqual(january.comparedPairs, 3)
        XCTAssertNotEqual(february.comparedPairs, 3)

        let evalOrigin = epochs[2].withLinkedOutcomes.records[0].originTimestampUTC
        let unfiltered = ForecastComparisonChartModel.build(
            archive: epochs[2].withLinkedOutcomes,
            exploration: ComparisonExploration(originTimestampUTC: evalOrigin)
        )
        let plotted = unfiltered.curves.filter { $0.kind == "aegis_point" && $0.availability == .available }
        XCTAssertEqual(plotted.count, 2)
        XCTAssertEqual(Set(plotted.map(\.id)).count, 2)
        XCTAssertEqual(unfiltered.errorSummary.matchedPairs, 0)
        XCTAssertNil(unfiltered.errorSummary.maeMgDl)
        let ridge = ForecastComparisonChartModel.build(
            archive: epochs[2].withLinkedOutcomes,
            exploration: ComparisonExploration(
                originTimestampUTC: evalOrigin,
                modelID: "synthetic-ridge",
                artifactVersion: "ridge-v1"
            )
        )
        XCTAssertEqual(ridge.errorSummary.maeMgDl, 0)
        XCTAssertEqual(ridge.errorSummary.matchedPairs, 2)
        XCTAssertTrue(ridge.offlineReadOnly)
        XCTAssertEqual(ridge.observationalFraming, MultiEpochRetrospectiveState.requiredFraming)
    }

    func testFramingSwapKeepsTheHashAndFailsTheOfflineGate() throws {
        let epochs = try makeEpochs()
        var relabeled = epochs[2].withLinkedOutcomes
        relabeled.shadowPredictionMeaning = "counterfactual_treatment_effect"
        XCTAssertNoThrow(try relabeled.validate())
        var rejected = epochs
        rejected[2].withLinkedOutcomes = relabeled
        XCTAssertThrowsError(try MultiEpochRetrospectiveState.validate(rejected)) { error in
            XCTAssertEqual(error as? MultiEpochArchiveError, .framing("independent-eval-2024-06"))
        }

        let encoded = try epochs[0].storedForecasts.canonicalData()
        let object = try JSONSerialization.jsonObject(with: encoded) as? [String: Any]
        var command = try XCTUnwrap(object)
        command["recommendedBolusUnits"] = 1.0
        let poisoned = try JSONSerialization.data(withJSONObject: command)
        XCTAssertThrowsError(try AegisArchiveV1.decodeValidated(from: poisoned)) { error in
            XCTAssertEqual(error as? ArchiveContractError, .treatmentCommand("recommendedBolusUnits"))
        }
    }

    func testMutatedForecastsOverlappingPeriodsAndDuplicateVersionsAreRejected() throws {
        let epochs = try makeEpochs()

        var mutated = epochs
        mutated[0].withLinkedOutcomes.records[0].experimentalForecasts[0].pointMgDl[0] = 1
        mutated[0].withLinkedOutcomes = try mutated[0].withLinkedOutcomes.sealed()
        XCTAssertThrowsError(try MultiEpochRetrospectiveState.validate(mutated)) { error in
            XCTAssertEqual(error as? MultiEpochArchiveError, .forecastMutated("training-2024-01"))
        }

        var overlap = epochs
        overlap[1].periodStartUTC = overlap[0].periodEndUTC
        XCTAssertThrowsError(try MultiEpochRetrospectiveState.validate(overlap)) { error in
            XCTAssertEqual(error as? MultiEpochArchiveError, .periodOverlap("training-2024-02"))
        }

        var attached = epochs
        attached[1].storedForecasts.maturedOutcomes = attached[1].withLinkedOutcomes.maturedOutcomes
        attached[1].storedForecasts = try attached[1].storedForecasts.sealed()
        XCTAssertThrowsError(try MultiEpochRetrospectiveState.validate(attached)) { error in
            XCTAssertEqual(error as? MultiEpochArchiveError, .outcomeAttachedToForecastBody("training-2024-02"))
        }

        let origin = "2024-03-01T00:00:00Z"
        let timing = try futureTiming(origin: origin, count: 1)
        let shared = try experimental(
            modelID: "synthetic-persistence",
            artifact: "train-v1",
            origin: origin,
            points: [100],
            timing: timing,
            mode: "training",
            calibration: "cal-train"
        )
        let other = try experimental(
            modelID: "synthetic-persistence",
            artifact: "train-v2",
            origin: origin,
            points: [90],
            timing: timing,
            mode: "training",
            calibration: "cal-train"
        )
        let distinct = try archive(
            id: "distinct-versions",
            createdAt: "2024-03-01T00:00:02Z",
            records: [try record(id: "record-distinct", origin: origin, forecasts: [shared, other], count: 1)],
            outcomes: [],
            revisions: []
        )
        XCTAssertEqual(distinct.records[0].experimentalForecasts.count, 2)
        var duplicate = distinct
        duplicate.records[0].experimentalForecasts = [shared, shared]
        XCTAssertThrowsError(try duplicate.sealed()) { error in
            XCTAssertEqual(error as? ArchiveContractError, .duplicate("experimental_forecast"))
        }
    }

    private func makeEpochs() throws -> [EpochArchivePair] {
        let januaryOrigin = "2024-01-03T12:00:00Z"
        let februaryOrigin = "2024-02-03T12:00:00Z"
        let evalOrigin = "2024-06-03T12:00:00Z"
        let january = try epoch(
            id: "training-2024-01",
            role: .training,
            periodStart: "2024-01-01T00:00:00Z",
            periodEnd: "2024-01-31T23:59:59Z",
            origin: januaryOrigin,
            recordID: "record-jan",
            forecasts: { timing in
                [
                    try experimental(
                        modelID: "synthetic-persistence",
                        artifact: "train-v1",
                        origin: januaryOrigin,
                        points: [100, 110],
                        timing: timing,
                        mode: ResearchEpochRole.training.rawValue,
                        calibration: "cal-train"
                    ),
                ]
            },
            pointCount: 2,
            outcomes: { stamps in
                [
                    outcome(
                        id: "jan-loser",
                        recordID: "record-jan",
                        linkedAt: "2024-01-03T20:00:00Z",
                        stamps: stamps,
                        values: [50, 50],
                        revision: 1,
                        recordedAt: "2024-01-03T16:00:00Z",
                        retracted: false
                    ),
                    outcome(
                        id: "jan-winner",
                        recordID: "record-jan",
                        linkedAt: "2024-01-03T20:00:00Z",
                        stamps: stamps,
                        values: [100, 100],
                        revision: 2,
                        recordedAt: "2024-01-03T18:00:00Z",
                        retracted: false
                    ),
                    outcome(
                        id: "jan-retracted",
                        recordID: "record-jan",
                        linkedAt: "2024-01-03T20:00:00Z",
                        stamps: stamps,
                        values: [1, 1],
                        revision: 3,
                        recordedAt: "2024-01-03T19:00:00Z",
                        retracted: true
                    ),
                ]
            },
            revisions: [
                ArchiveRevision(
                    revisionID: "jan-rev-1",
                    createdAtUTC: "2024-01-03T16:00:00Z",
                    summary: "Recorded the first matured outcome."
                ),
                ArchiveRevision(
                    revisionID: "jan-rev-2",
                    createdAtUTC: "2024-01-03T18:00:00Z",
                    summary: "Replaced revision 1. Completed evidence keeps the winning matured outcome only."
                ),
            ],
            storedCreatedAt: "2024-01-03T12:00:01Z",
            linkedCreatedAt: "2024-01-03T20:00:01Z"
        )
        let february = try epoch(
            id: "training-2024-02",
            role: .training,
            periodStart: "2024-02-01T00:00:00Z",
            periodEnd: "2024-02-29T23:59:59Z",
            origin: februaryOrigin,
            recordID: "record-feb",
            forecasts: { timing in
                [
                    try experimental(
                        modelID: "synthetic-persistence",
                        artifact: "train-v1",
                        origin: februaryOrigin,
                        points: [90],
                        timing: timing,
                        mode: ResearchEpochRole.training.rawValue,
                        calibration: "cal-train"
                    ),
                ]
            },
            pointCount: 1,
            outcomes: { stamps in
                [
                    outcome(
                        id: "feb-winner",
                        recordID: "record-feb",
                        linkedAt: "2024-02-03T18:00:00Z",
                        stamps: stamps,
                        values: [100],
                        revision: 0,
                        recordedAt: "2024-02-03T18:00:00Z",
                        retracted: false
                    ),
                ]
            },
            revisions: [],
            storedCreatedAt: "2024-02-03T12:00:01Z",
            linkedCreatedAt: "2024-02-03T18:00:01Z"
        )
        let evaluation = try epoch(
            id: "independent-eval-2024-06",
            role: .independentEvaluation,
            periodStart: "2024-06-01T00:00:00Z",
            periodEnd: "2024-06-30T23:59:59Z",
            origin: evalOrigin,
            recordID: "record-eval",
            forecasts: { timing in
                [
                    try experimental(
                        modelID: "synthetic-persistence",
                        artifact: "eval-v2",
                        origin: evalOrigin,
                        points: [130, 130],
                        timing: timing,
                        mode: ResearchEpochRole.independentEvaluation.rawValue,
                        calibration: "cal-eval"
                    ),
                    try experimental(
                        modelID: "synthetic-ridge",
                        artifact: "ridge-v1",
                        origin: evalOrigin,
                        points: [100, 100],
                        timing: timing,
                        mode: ResearchEpochRole.independentEvaluation.rawValue,
                        calibration: "cal-eval"
                    ),
                ]
            },
            pointCount: 2,
            outcomes: { stamps in
                [
                    outcome(
                        id: "eval-winner",
                        recordID: "record-eval",
                        linkedAt: "2024-06-03T18:00:00Z",
                        stamps: stamps,
                        values: [100, 100],
                        revision: 0,
                        recordedAt: "2024-06-03T18:00:00Z",
                        retracted: false
                    ),
                ]
            },
            revisions: [],
            storedCreatedAt: "2024-06-03T12:00:01Z",
            linkedCreatedAt: "2024-06-03T18:00:01Z"
        )
        return [january, february, evaluation]
    }

    private func epoch(
        id: String,
        role: ResearchEpochRole,
        periodStart: String,
        periodEnd: String,
        origin: String,
        recordID: String,
        forecasts: (TrajectoryTiming) throws -> [ArchiveExperimentalForecast],
        pointCount: Int,
        outcomes: ([String]) -> [MaturedOutcome],
        revisions: [ArchiveRevision],
        storedCreatedAt: String,
        linkedCreatedAt: String
    ) throws -> EpochArchivePair {
        let timing = try futureTiming(origin: origin, count: pointCount)
        let stamps = try predictedStamps(origin: origin, count: pointCount)
        let built = try forecasts(timing)
        let storedRecord = try record(id: recordID, origin: origin, forecasts: built, count: pointCount)
        let stored = try archive(
            id: id + "-forecasts",
            createdAt: storedCreatedAt,
            records: [storedRecord],
            outcomes: [],
            revisions: []
        )
        let linked = try archive(
            id: id + "-matured",
            createdAt: linkedCreatedAt,
            records: [storedRecord],
            outcomes: outcomes(stamps),
            revisions: revisions
        )
        return EpochArchivePair(
            epochID: id,
            role: role,
            periodStartUTC: periodStart,
            periodEndUTC: periodEnd,
            storedForecasts: stored,
            withLinkedOutcomes: linked
        )
    }

    private func futureTiming(origin: String, count: Int) throws -> TrajectoryTiming {
        let first = try XCTUnwrap(UTCTimestamp.addSeconds(origin, seconds: 300))
        return TrajectoryTiming(
            originUTC: origin,
            convention: "future_only",
            firstPredictedUTC: first,
            firstStepOffsetSeconds: 300,
            stepSeconds: 300,
            pointCount: count
        )
    }

    private func predictedStamps(origin: String, count: Int) throws -> [String] {
        try (0..<count).map { index in
            try XCTUnwrap(UTCTimestamp.addSeconds(origin, seconds: 300 + index * 300))
        }
    }

    private func experimental(
        modelID: String,
        artifact: String,
        origin: String,
        points: [Double],
        timing: TrajectoryTiming,
        mode: String,
        calibration: String
    ) throws -> ArchiveExperimentalForecast {
        ArchiveExperimentalForecast(
            modelID: modelID,
            artifactVersion: artifact,
            featureContractVersion: "cgm.v1",
            originTimestampUTC: origin,
            generatedAtUTC: origin,
            stepMinutes: 5,
            pointMgDl: points,
            quantiles: [
                "0.05": points.map { $0 - 20 },
                "0.95": points.map { $0 + 20 },
            ],
            eligible: true,
            resourceMetrics: ["elapsed_ms": "0", "host": "synthetic"],
            trajectoryTiming: timing,
            evaluationMode: mode,
            calibrationVersion: calibration
        )
    }

    private func record(
        id: String,
        origin: String,
        forecasts: [ArchiveExperimentalForecast],
        count: Int
    ) throws -> ArchiveRecord {
        let timing = try XCTUnwrap(forecasts.first?.trajectoryTiming)
        return ArchiveRecord(
            recordID: id,
            originTimestampUTC: origin,
            availabilityTimestampUTC: origin,
            cgmHistory: [
                ArchiveGlucosePoint(timestampUTC: origin, valueMgDl: 100, status: "ok"),
            ],
            nativeForecasts: [
                ArchiveNativeForecast(
                    forecastID: "native-" + id,
                    scenario: "IOB",
                    originTimestampUTC: origin,
                    stepMinutes: 5,
                    valuesMgDl: Array(repeating: 100, count: count),
                    available: true,
                    trajectoryTiming: timing
                ),
            ],
            experimentalForecasts: forecasts
        )
    }

    private func outcome(
        id: String,
        recordID: String,
        linkedAt: String,
        stamps: [String],
        values: [Double],
        revision: Int,
        recordedAt: String,
        retracted: Bool
    ) -> MaturedOutcome {
        MaturedOutcome(
            outcomeID: id,
            recordID: recordID,
            linkedAtUTC: linkedAt,
            observations: zip(stamps, values).map {
                MaturedObservation(timestampUTC: $0.0, valueMgDl: $0.1, status: "ok")
            },
            maturityStatus: "matured",
            treatmentRegimeProvenance: [
                "kind": "observed_regime_label",
                "counterfactual_treatment_outcome": "false",
                "label": "synthetic_observational",
            ],
            revisionNumber: revision,
            recordedAtUTC: recordedAt,
            retracted: retracted
        )
    }

    private func archive(
        id: String,
        createdAt: String,
        records: [ArchiveRecord],
        outcomes: [MaturedOutcome],
        revisions: [ArchiveRevision]
    ) throws -> AegisArchiveV1 {
        try AegisArchiveV1(
            archiveID: id,
            createdAtUTC: createdAt,
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "synthetic",
                controllerVersion: "synthetic",
                deviceClass: "synthetic-host",
                synthetic: true
            ),
            records: records,
            maturedOutcomes: outcomes,
            revisions: revisions,
            shadowPredictionMeaning: MultiEpochRetrospectiveState.requiredFraming
        ).sealed()
    }

    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
