import XCTest
@testable import AegisObservationalCore

final class RetrospectiveVisualizationTests: XCTestCase {
    func testMultiEpochChartsShowNativeTrajectoriesVersionsGlucoseTimingAndUncertainty() throws {
        let epochs = try makeEpochs()
        let state = try MultiEpochRetrospectiveState.validate(epochs)
        XCTAssertEqual(state.epochs.map(\.epochID), [
            "training-2024-01",
            "training-2024-03",
            "independent-eval-2024-06",
        ])
        XCTAssertTrue(state.offlineReadOnly)
        XCTAssertFalse(state.liveOverlayAuthorized)
        XCTAssertFalse(state.dosingAdviceAuthorized)
        XCTAssertFalse(state.readsLiveObserver)
        XCTAssertFalse(state.activeDeviceInstallationAuthorized)
        XCTAssertFalse(state.poolsEvidenceAcrossEpochs)
        XCTAssertTrue(state.epochs.allSatisfy(\.offlineReadOnly))

        let januaryArchive = epochs[0].withLinkedOutcomes
        let januaryOrigin = januaryArchive.records[0].originTimestampUTC
        let january = ForecastComparisonChartModel.build(
            archive: januaryArchive,
            exploration: ComparisonExploration(
                originTimestampUTC: januaryOrigin,
                modelID: "frozen-contextual-lgb",
                artifactVersion: "ensemble-v1"
            )
        )
        assertOfflineSynthetic(january)
        XCTAssertEqual(january.forecastOriginUTC, "2024-01-03T12:00:00Z")
        XCTAssertEqual(january.selectedRecordID, "record-jan")
        XCTAssertEqual(
            january.evidenceProvenance,
            EvidenceProvenance.resolve(synthetic: true)
        )
        XCTAssertFalse(january.evidenceProvenance.mayDisplayAsPersonalEvidence)
        XCTAssertTrue(january.evidenceProvenance.label.contains("not personal research evidence"))
        XCTAssertEqual(january.evidenceProvenance.evidenceClass, .synthetic)

        let iob = try XCTUnwrap(january.curves.first { $0.scenario == "IOB" })
        XCTAssertEqual(iob.availability, .available)
        XCTAssertEqual(iob.timestampSource, .trajectoryTiming)
        XCTAssertEqual(iob.points.map(\.valueMgDl), [100, 102])
        XCTAssertEqual(iob.points.map(\.timestampUTC), [
            "2024-01-03T12:05:00Z",
            "2024-01-03T12:10:00Z",
        ])
        let cob = try XCTUnwrap(january.curves.first { $0.scenario == "COB" })
        XCTAssertEqual(cob.points.map(\.valueMgDl), [108, 109])
        XCTAssertEqual(cob.timestampSource, .trajectoryTiming)
        let missing = try XCTUnwrap(january.curves.first { $0.scenario == "UAM" })
        XCTAssertEqual(missing.availability, .unavailable)
        XCTAssertEqual(missing.id, "native-missing-UAM")
        XCTAssertTrue(missing.points.isEmpty)
        let expired = try XCTUnwrap(january.curves.first { $0.scenario == "ZT" })
        XCTAssertEqual(expired.availability, .expired)
        XCTAssertEqual(expired.availabilityLabel, "expired")
        XCTAssertTrue(expired.points.isEmpty)
        XCTAssertEqual(expired.originalTimestamps, [
            "2024-01-03T12:05:00Z",
            "2024-01-03T12:10:00Z",
        ])
        let storedZT = try XCTUnwrap(
            januaryArchive.records[0].nativeForecasts.first { $0.scenario == "ZT" }
        )
        XCTAssertEqual(storedZT.valuesMgDl, [1, 1])

        let point = try XCTUnwrap(january.curves.first { $0.kind == "aegis_point" && $0.availability == .available })
        XCTAssertEqual(point.timestampSource, .trajectoryTiming)
        XCTAssertTrue(point.id.contains("frozen-contextual-lgb"))
        XCTAssertTrue(point.id.contains("ensemble-v1"))
        XCTAssertTrue(point.id.contains("cal-v1"))
        XCTAssertEqual(point.points.map(\.valueMgDl), [110, 120])
        XCTAssertEqual(point.points.map(\.timestampUTC), iob.points.map(\.timestampUTC))
        let lower = try XCTUnwrap(january.curves.first { $0.kind == "aegis_lower" })
        let upper = try XCTUnwrap(january.curves.first { $0.kind == "aegis_upper" })
        XCTAssertEqual(lower.points.map(\.valueMgDl), [90, 100])
        XCTAssertEqual(upper.points.map(\.valueMgDl), [130, 140])
        XCTAssertEqual(lower.availability, .available)
        XCTAssertEqual(upper.availability, .available)
        let matured = try XCTUnwrap(january.curves.first { $0.kind == "matured" })
        XCTAssertEqual(matured.points.map(\.valueMgDl), [100, 100])
        XCTAssertEqual(matured.points.map(\.timestampUTC), point.points.map(\.timestampUTC))
        XCTAssertEqual(january.errorSummary.matchedPairs, 2)
        XCTAssertEqual(january.errorSummary.maeMgDl, 15)
        XCTAssertEqual(january.errorSummary.rmseMgDl, (250.0).squareRoot())
        XCTAssertEqual(january.coverageSummary.matchedPairs, 2)
        XCTAssertEqual(january.coverageSummary.coverage, 1)

        let lstm = ForecastComparisonChartModel.build(
            archive: januaryArchive,
            exploration: ComparisonExploration(
                originTimestampUTC: januaryOrigin,
                modelID: "frozen-contextual-lstm",
                artifactVersion: "lstm-v3"
            )
        )
        let lstmPoint = try XCTUnwrap(lstm.curves.first { $0.kind == "aegis_point" && $0.availability == .available })
        XCTAssertTrue(lstmPoint.id.contains("lstm-v3"))
        XCTAssertEqual(lstmPoint.points.map(\.valueMgDl), [100, 100])
        XCTAssertEqual(lstm.errorSummary.maeMgDl, 0)
        let uncertainty = try XCTUnwrap(lstm.curves.first { $0.kind == "aegis_uncertainty" })
        XCTAssertEqual(uncertainty.availability, .unavailable)
        XCTAssertEqual(uncertainty.availabilityLabel, "uncertainty_unavailable")
        XCTAssertTrue(uncertainty.points.isEmpty)
        XCTAssertNil(lstm.coverageSummary.coverage)
        XCTAssertFalse(lstm.curves.contains { $0.kind == "aegis_lower" && $0.availability == .available })

        let unfiltered = ForecastComparisonChartModel.build(
            archive: januaryArchive,
            exploration: ComparisonExploration(originTimestampUTC: januaryOrigin)
        )
        let plotted = unfiltered.curves.filter { $0.kind == "aegis_point" && $0.availability == .available }
        XCTAssertEqual(plotted.count, 2)
        XCTAssertEqual(Set(plotted.map(\.id)).count, 2)
        XCTAssertEqual(unfiltered.errorSummary.matchedPairs, 0)
        XCTAssertNil(unfiltered.errorSummary.maeMgDl)

        let dashboard = HistoricalPerformanceDashboard.build(archive: januaryArchive)
        XCTAssertEqual(dashboard.evidenceProvenance, january.evidenceProvenance)
        XCTAssertTrue(dashboard.contextFindings.contains(dashboard.evidenceProvenance.label))
        XCTAssertTrue(dashboard.offlineReadOnly)
        XCTAssertFalse(dashboard.dosingAdviceAuthorized)
        XCTAssertFalse(dashboard.configuresMLHyperparameters)
        XCTAssertEqual(dashboard.rows.map(\.versionKey.artifactVersionOrHash), ["ensemble-v1", "lstm-v3"])
        XCTAssertEqual(dashboard.rows.map(\.versionKey.evaluationProtocol), ["training", "training"])
        XCTAssertEqual(dashboard.rows[0].horizons.map(\.horizonMinutes), [5, 10])
        XCTAssertEqual(dashboard.rows[0].horizons.map(\.maeMgDl), [10, 20])
        XCTAssertEqual(dashboard.rows[1].horizons.map(\.maeMgDl), [0, 0])
        XCTAssertEqual(dashboard.rows[0].versionKey.calibrationVersion, "cal-v1")
        XCTAssertEqual(dashboard.rows[1].coverage, nil)

        let march = state.epochs[1]
        XCTAssertEqual(march.chart.forecastOriginUTC, "2024-03-03T12:00:00Z")
        XCTAssertEqual(march.chart.errorSummary.maeMgDl, 10)
        XCTAssertTrue(march.chart.curves.contains { $0.id.contains("ensemble-v2") })
        XCTAssertNotEqual(march.chart.forecastOriginUTC, january.forecastOriginUTC)
        XCTAssertEqual(march.chart.evidenceProvenance.evidenceClass, .synthetic)
        XCTAssertEqual(
            march.chart.curves.first { $0.kind == "matured" }?.points.map(\.valueMgDl),
            [100]
        )

        let evaluation = state.epochs[2]
        XCTAssertEqual(evaluation.dashboard.rows.map(\.versionKey.evaluationProtocol), [
            "independent_evaluation",
            "independent_evaluation",
        ])
        XCTAssertEqual(evaluation.chart.forecastOriginUTC, "2024-06-03T12:00:00Z")
        XCTAssertEqual(evaluation.chart.errorSummary.maeMgDl, 30)
        let evalOrigin = epochs[2].withLinkedOutcomes.records[0].originTimestampUTC
        let ridge = ForecastComparisonChartModel.build(
            archive: epochs[2].withLinkedOutcomes,
            exploration: ComparisonExploration(
                originTimestampUTC: evalOrigin,
                modelID: "frozen-contextual-lstm",
                artifactVersion: "lstm-eval"
            )
        )
        XCTAssertEqual(ridge.errorSummary.maeMgDl, 0)
        XCTAssertEqual(ridge.curves.first { $0.kind == "aegis_point" }?.points.map(\.valueMgDl), [100, 100])
        assertOfflineSynthetic(ridge)
        let missingOrigin = ForecastComparisonChartModel.build(
            archive: januaryArchive,
            exploration: ComparisonExploration(originTimestampUTC: "2024-01-03T18:00:00Z")
        )
        XCTAssertNil(missingOrigin.forecastOriginUTC)
        XCTAssertEqual(missingOrigin.evidenceProvenance.evidenceClass, .synthetic)
        XCTAssertTrue(missingOrigin.curves.isEmpty)
        XCTAssertTrue(missingOrigin.offlineReadOnly)
    }

    func testSyntheticArchivesCannotBeLabeledAsPersonalEvidence() throws {
        let synthetic = try sealedArchive(synthetic: true, archiveID: "synthetic-label")
        let personal = try sealedArchive(synthetic: false, archiveID: "personal-label")
        let syntheticChart = ForecastComparisonChartModel.build(
            archive: synthetic,
            exploration: ComparisonExploration()
        )
        let personalChart = ForecastComparisonChartModel.build(
            archive: personal,
            exploration: ComparisonExploration()
        )
        let syntheticDashboard = HistoricalPerformanceDashboard.build(archive: synthetic)
        let personalDashboard = HistoricalPerformanceDashboard.build(archive: personal)
        XCTAssertEqual(syntheticChart.evidenceProvenance.evidenceClass, .synthetic)
        XCTAssertFalse(syntheticChart.evidenceProvenance.mayDisplayAsPersonalEvidence)
        XCTAssertEqual(syntheticDashboard.evidenceProvenance, syntheticChart.evidenceProvenance)
        XCTAssertNotEqual(syntheticChart.evidenceProvenance, personalChart.evidenceProvenance)
        XCTAssertEqual(personalChart.evidenceProvenance.evidenceClass, .personal)
        XCTAssertTrue(personalChart.evidenceProvenance.mayDisplayAsPersonalEvidence)
        XCTAssertFalse(personalChart.evidenceProvenance.label.contains("not personal research evidence"))
        XCTAssertTrue(personalDashboard.contextFindings.contains(personalChart.evidenceProvenance.label))
        XCTAssertFalse(personalDashboard.contextFindings.contains(syntheticChart.evidenceProvenance.label))
        assertOfflineSynthetic(syntheticChart)
        XCTAssertTrue(personalChart.offlineReadOnly)
        XCTAssertFalse(personalChart.liveOverlayAuthorized)
        XCTAssertFalse(personalChart.dosingAdviceAuthorized)
        XCTAssertFalse(personalDashboard.dosingAdviceAuthorized)
        XCTAssertEqual(syntheticChart.forecastOriginUTC, "2024-01-03T12:00:00Z")
        XCTAssertEqual(personalChart.forecastOriginUTC, "2024-01-03T12:00:00Z")

        let harness = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/AegisObservationalHarness/RetrospectiveResearchViews.swift")
        let views = try String(contentsOf: harness, encoding: .utf8)
        XCTAssertTrue(views.contains("model.evidenceProvenance.label"))
        XCTAssertTrue(views.contains("Forecast origin"))
        XCTAssertTrue(views.contains("Offline read-only archive."))
        XCTAssertFalse(views.contains("startLiveOverlay"))
        XCTAssertFalse(views.contains("addObserver"))
    }

    private func assertOfflineSynthetic(_ chart: ForecastComparisonChartModel) {
        XCTAssertTrue(chart.offlineReadOnly)
        XCTAssertFalse(chart.liveOverlayAuthorized)
        XCTAssertFalse(chart.alertsAuthorized)
        XCTAssertFalse(chart.widgetsAuthorized)
        XCTAssertFalse(chart.liveActivitiesAuthorized)
        XCTAssertFalse(chart.dosingAdviceAuthorized)
        XCTAssertEqual(chart.deferredFifthCurve, "DEFERRED")
        XCTAssertEqual(chart.evidenceProvenance.evidenceClass, .synthetic)
        XCTAssertEqual(chart.observationalFraming, MultiEpochRetrospectiveState.requiredFraming)
    }

    private func makeEpochs() throws -> [EpochArchivePair] {
        let january = try epoch(
            id: "training-2024-01",
            role: .training,
            periodStart: "2024-01-01T00:00:00Z",
            periodEnd: "2024-01-31T23:59:59Z",
            origin: "2024-01-03T12:00:00Z",
            recordID: "record-jan",
            forecasts: januaryForecasts,
            pointCount: 2,
            matured: [100, 100],
            storedCreatedAt: "2024-01-03T12:00:01Z",
            linkedCreatedAt: "2024-01-03T20:00:01Z"
        )
        let march = try epoch(
            id: "training-2024-03",
            role: .training,
            periodStart: "2024-03-01T00:00:00Z",
            periodEnd: "2024-03-31T23:59:59Z",
            origin: "2024-03-03T12:00:00Z",
            recordID: "record-mar",
            forecasts: marchForecasts,
            pointCount: 1,
            matured: [100],
            storedCreatedAt: "2024-03-03T12:00:01Z",
            linkedCreatedAt: "2024-03-03T18:00:01Z"
        )
        let evaluation = try epoch(
            id: "independent-eval-2024-06",
            role: .independentEvaluation,
            periodStart: "2024-06-01T00:00:00Z",
            periodEnd: "2024-06-30T23:59:59Z",
            origin: "2024-06-03T12:00:00Z",
            recordID: "record-eval",
            forecasts: evaluationForecasts,
            pointCount: 2,
            matured: [100, 100],
            storedCreatedAt: "2024-06-03T12:00:01Z",
            linkedCreatedAt: "2024-06-03T18:00:01Z"
        )
        return [january, march, evaluation]
    }

    private func januaryForecasts(origin: String, timing: TrajectoryTiming) -> [ArchiveExperimentalForecast] {
        [
            experimental(
                modelID: "frozen-contextual-lgb",
                artifact: "ensemble-v1",
                origin: origin,
                points: [110, 120],
                quantiles: ["0.05": [90, 100], "0.95": [130, 140]],
                timing: timing,
                mode: ResearchEpochRole.training.rawValue,
                calibration: "cal-v1"
            ),
            experimental(
                modelID: "frozen-contextual-lstm",
                artifact: "lstm-v3",
                origin: origin,
                points: [100, 100],
                quantiles: [:],
                timing: timing,
                mode: ResearchEpochRole.training.rawValue,
                calibration: "cal-none"
            ),
        ]
    }

    private func marchForecasts(origin: String, timing: TrajectoryTiming) -> [ArchiveExperimentalForecast] {
        [
            experimental(
                modelID: "frozen-contextual-lgb",
                artifact: "ensemble-v2",
                origin: origin,
                points: [90],
                quantiles: ["0.05": [80], "0.95": [100]],
                timing: timing,
                mode: ResearchEpochRole.training.rawValue,
                calibration: "cal-v1"
            ),
        ]
    }

    private func evaluationForecasts(origin: String, timing: TrajectoryTiming) -> [ArchiveExperimentalForecast] {
        [
            experimental(
                modelID: "frozen-contextual-lgb",
                artifact: "eval-v2",
                origin: origin,
                points: [130, 130],
                quantiles: ["0.05": [110, 110], "0.95": [150, 150]],
                timing: timing,
                mode: ResearchEpochRole.independentEvaluation.rawValue,
                calibration: "cal-eval"
            ),
            experimental(
                modelID: "frozen-contextual-lstm",
                artifact: "lstm-eval",
                origin: origin,
                points: [100, 100],
                quantiles: ["0.05": [80, 80], "0.95": [120, 120]],
                timing: timing,
                mode: ResearchEpochRole.independentEvaluation.rawValue,
                calibration: "cal-eval"
            ),
        ]
    }

    private func epoch(
        id: String,
        role: ResearchEpochRole,
        periodStart: String,
        periodEnd: String,
        origin: String,
        recordID: String,
        forecasts: (String, TrajectoryTiming) -> [ArchiveExperimentalForecast],
        pointCount: Int,
        matured: [Double],
        storedCreatedAt: String,
        linkedCreatedAt: String
    ) throws -> EpochArchivePair {
        let timing = try futureTiming(origin: origin, count: pointCount)
        let stamps = try predictedStamps(origin: origin, count: pointCount)
        let record = try researchRecord(
            id: recordID,
            origin: origin,
            forecasts: forecasts(origin, timing),
            count: pointCount
        )
        let stored = try archive(
            id: id + "-forecasts",
            createdAt: storedCreatedAt,
            records: [record],
            outcomes: [],
            synthetic: true
        )
        let linked = try archive(
            id: id + "-matured",
            createdAt: linkedCreatedAt,
            records: [record],
            outcomes: [
                MaturedOutcome(
                    outcomeID: id + "-winner",
                    recordID: recordID,
                    linkedAtUTC: linkedCreatedAt,
                    observations: zip(stamps, matured).map {
                        MaturedObservation(timestampUTC: $0.0, valueMgDl: $0.1, status: "ok")
                    },
                    maturityStatus: "matured",
                    treatmentRegimeProvenance: [
                        "kind": "observed_regime_label",
                        "counterfactual_treatment_outcome": "false",
                        "label": "synthetic_observational",
                    ],
                    revisionNumber: 0,
                    recordedAtUTC: linkedCreatedAt,
                    retracted: false
                ),
            ],
            synthetic: true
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

    private func sealedArchive(synthetic: Bool, archiveID: String) throws -> AegisArchiveV1 {
        let origin = "2024-01-03T12:00:00Z"
        let timing = try futureTiming(origin: origin, count: 2)
        let stamps = try predictedStamps(origin: origin, count: 2)
        let record = try researchRecord(
            id: archiveID + "-record",
            origin: origin,
            forecasts: januaryForecasts(origin: origin, timing: timing),
            count: 2
        )
        return try archive(
            id: archiveID,
            createdAt: "2024-01-03T20:00:01Z",
            records: [record],
            outcomes: [
                MaturedOutcome(
                    outcomeID: archiveID + "-winner",
                    recordID: archiveID + "-record",
                    linkedAtUTC: "2024-01-03T20:00:01Z",
                    observations: zip(stamps, [100.0, 100.0]).map {
                        MaturedObservation(timestampUTC: $0.0, valueMgDl: $0.1, status: "ok")
                    },
                    maturityStatus: "matured",
                    treatmentRegimeProvenance: [
                        "kind": "observed_regime_label",
                        "counterfactual_treatment_outcome": "false",
                        "label": synthetic ? "synthetic_observational" : "personal_observational_fixture",
                    ],
                    revisionNumber: 0,
                    recordedAtUTC: "2024-01-03T20:00:01Z",
                    retracted: false
                ),
            ],
            synthetic: synthetic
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
        quantiles: [String: [Double]],
        timing: TrajectoryTiming,
        mode: String,
        calibration: String
    ) -> ArchiveExperimentalForecast {
        ArchiveExperimentalForecast(
            modelID: modelID,
            artifactVersion: artifact,
            featureContractVersion: "cgm.v1",
            originTimestampUTC: origin,
            generatedAtUTC: origin,
            stepMinutes: 5,
            pointMgDl: points,
            quantiles: quantiles,
            eligible: true,
            resourceMetrics: ["elapsed_ms": "0", "host": "synthetic"],
            trajectoryTiming: timing,
            evaluationMode: mode,
            calibrationVersion: calibration
        )
    }

    private func researchRecord(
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
                    forecastID: "iob-" + id,
                    scenario: "IOB",
                    originTimestampUTC: origin,
                    stepMinutes: 5,
                    valuesMgDl: count == 1 ? [100] : [100, 102],
                    available: true,
                    trajectoryTiming: timing
                ),
                ArchiveNativeForecast(
                    forecastID: "cob-" + id,
                    scenario: "COB",
                    originTimestampUTC: origin,
                    stepMinutes: 5,
                    valuesMgDl: count == 1 ? [108] : [108, 109],
                    available: true,
                    trajectoryTiming: timing
                ),
                ArchiveNativeForecast(
                    forecastID: "zt-" + id,
                    scenario: "ZT",
                    originTimestampUTC: origin,
                    stepMinutes: 5,
                    valuesMgDl: Array(repeating: 1, count: count),
                    available: true,
                    metadata: ["availability": "expired"],
                    trajectoryTiming: timing
                ),
            ],
            experimentalForecasts: forecasts
        )
    }

    private func archive(
        id: String,
        createdAt: String,
        records: [ArchiveRecord],
        outcomes: [MaturedOutcome],
        synthetic: Bool
    ) throws -> AegisArchiveV1 {
        try AegisArchiveV1(
            archiveID: id,
            createdAtUTC: createdAt,
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "synthetic-fixture",
                controllerVersion: "synthetic-fixture",
                deviceClass: synthetic ? "synthetic-host" : "personal-research-fixture",
                synthetic: synthetic
            ),
            records: records,
            maturedOutcomes: outcomes,
            revisions: [],
            shadowPredictionMeaning: MultiEpochRetrospectiveState.requiredFraming
        ).sealed()
    }
}
