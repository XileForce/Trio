import XCTest
@testable import AegisObservationalCore
#if canImport(SwiftUI)
import AegisObservationalHarness
import SwiftUI
#endif

final class RetrospectiveUIModelTests: XCTestCase {
    #if canImport(SwiftUI)
    @MainActor
    func testSyntheticChartRendersInSwiftUI() async throws {
        let archive = try chartArchive().sealed()
        let model = ForecastComparisonChartModel.build(
            archive: archive,
            exploration: ComparisonExploration(horizonMinutes: 30, modelID: "aegis-1")
        )
        let renderer = ImageRenderer(content: ForecastComparisonChartView(model: model))
        renderer.proposedSize = ProposedViewSize(width: 390, height: nil)
        let image = try XCTUnwrap(renderer.cgImage)
        XCTAssertGreaterThan(image.width, 0)
        XCTAssertGreaterThan(image.height, 0)
    }
    #endif

    func testChartPreservesScenarioTimestampsAndLabelsMissingCurves() throws {
        let archive = try chartArchive().sealed()
        var exploration = ComparisonExploration(horizonMinutes: 30, modelID: "aegis-1")
        exploration.enabledScenarios.remove("IOB")
        let chart = ForecastComparisonChartModel.build(archive: archive, exploration: exploration)
        let uam = try XCTUnwrap(chart.curves.first { $0.scenario == "UAM" })
        XCTAssertEqual(uam.originalTimestamps, ["2024-01-01T00:00:00Z", "2024-01-01T00:07:00Z"])
        XCTAssertEqual(uam.points.map(\.timestampUTC), ["2024-01-01T00:00:00Z", "2024-01-01T00:07:00Z"])
        XCTAssertEqual(uam.timestampSource, .original)
        XCTAssertFalse(uam.points.contains { $0.timestampUTC == "2024-01-01T00:05:00Z" })

        let expired = try XCTUnwrap(chart.curves.first { $0.scenario == "ZT" })
        XCTAssertEqual(expired.availability, .expired)
        XCTAssertEqual(expired.availabilityLabel, "expired")
        XCTAssertTrue(expired.points.isEmpty)
        XCTAssertEqual(expired.originalTimestamps, ["2024-01-01T00:00:00Z"])

        XCTAssertTrue(chart.hiddenByToggle.contains("IOB"))
        XCTAssertFalse(chart.curves.contains { $0.scenario == "IOB" })
        let cob = try XCTUnwrap(chart.curves.first { $0.scenario == "COB" })
        XCTAssertEqual(cob.availabilityLabel, "unavailable")
        XCTAssertTrue(cob.points.isEmpty)

        let cgm = try XCTUnwrap(chart.curves.first { $0.kind == "cgm" })
        XCTAssertEqual(cgm.points.map(\.valueMgDl), [100])
        XCTAssertFalse(cgm.points.contains { $0.valueMgDl == 0 })

        let aegis = try XCTUnwrap(chart.curves.first { $0.kind == "aegis_point" && $0.availability == .available })
        XCTAssertEqual(aegis.points.map(\.timestampUTC), ["2024-01-01T00:00:00Z", "2024-01-01T00:30:00Z"])
        XCTAssertEqual(chart.errorSummary.matchedPairs, 2)
        XCTAssertEqual(chart.errorSummary.maeMgDl, 0)
        XCTAssertEqual(chart.errorSummary.rmseMgDl, 0)
        XCTAssertEqual(chart.coverageSummary.coverage, 1)
        XCTAssertEqual(chart.deferredFifthCurve, "DEFERRED")
        XCTAssertFalse(chart.liveOverlayAuthorized)
        XCTAssertFalse(chart.alertsAuthorized)
        XCTAssertFalse(chart.widgetsAuthorized)
        XCTAssertFalse(chart.liveActivitiesAuthorized)
        XCTAssertFalse(chart.dosingAdviceAuthorized)

        let ineligible = ForecastComparisonChartModel.build(
            archive: archive,
            exploration: ComparisonExploration(modelID: "aegis-abstain")
        )
        let abstained = try XCTUnwrap(ineligible.curves.first { $0.availability == .abstained })
        XCTAssertTrue(abstained.points.isEmpty)
        XCTAssertFalse(abstained.points.contains { $0.valueMgDl == 999 })
        XCTAssertEqual(abstained.availabilityLabel, "not_eligible")
    }

    func testDashboardReportsExactErrorAndEvidenceLimits() throws {
        let small = try chartArchive().sealed()
        let dashboard = HistoricalPerformanceDashboard.build(archive: small)
        XCTAssertEqual(dashboard.evidenceSufficiency, .insufficient)
        XCTAssertFalse(dashboard.configuresMLHyperparameters)
        XCTAssertFalse(dashboard.dosingAdviceAuthorized)
        XCTAssertEqual(dashboard.deferredFifthCurve, "DEFERRED")
        XCTAssertEqual(dashboard.evaluationPeriod.startUTC, "2024-01-01T00:00:00Z")
        let row = try XCTUnwrap(dashboard.rows.first { $0.modelID == "aegis-1" })
        XCTAssertEqual(row.artifactVersion, "v1")
        XCTAssertEqual(row.horizons.map(\.maeMgDl), [0, 0])
        XCTAssertEqual(row.horizons.map(\.rmseMgDl), [0, 0])
        XCTAssertEqual(row.coverage, 1)
        XCTAssertTrue(dashboard.contextFindings.contains("No wearable context is present on aegis.archive.v1 records."))
        XCTAssertTrue(dashboard.contextFindings.contains("Archive source_provenance.synthetic is true; metrics are not clinical evidence."))

        let enough = try sufficientArchive().sealed()
        let full = HistoricalPerformanceDashboard.build(archive: enough)
        XCTAssertEqual(full.evidenceSufficiency, .insufficient)
        XCTAssertEqual(full.rows.first?.maturedOutcomeCount, 1)
        XCTAssertEqual(full.rows.first?.distinctCalendarDayCount, 1)
        XCTAssertEqual(full.rows.first?.horizons.first?.maeMgDl, 1)
        XCTAssertEqual(full.rows.first?.horizons.first?.rmseMgDl, 1)
        XCTAssertEqual(full.rows.map(\.modelID), ["exact", "offset"])
        XCTAssertEqual(full.rows.first { $0.modelID == "offset" }?.horizons.first?.maeMgDl, 2)
    }

    func testSettingsSurfaceDoesNotExposeHyperparameters() throws {
        let view = ResearchSettingsPresenter.present(
            settings: .disabledDefault,
            operatingState: .disabled,
            storedRecordCount: .unknown,
            lastEvaluation: nil,
            evictedCount: 0,
            lastError: nil,
            latestResource: nil,
            modelProvenance: nil
        )
        XCTAssertFalse(view.researchEnabled)
        XCTAssertFalse(view.configuresMLHyperparameters)
        XCTAssertEqual(view.fifthMainDashboardCurve, "DEFERRED")
        XCTAssertFalse(view.exposesWidgets)
        XCTAssertFalse(view.exposesLiveActivities)
        XCTAssertFalse(view.exposesDosingAdvice)

        let source = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/AegisObservationalHarness/AegisResearchSettingsView.swift")
        let text = try String(contentsOf: source, encoding: .utf8)
        let required = [
            "Enable Aegis research",
            "Status",
            "Historical comparisons",
            "Model performance",
            "Model provenance",
            "Optional wearable context",
            "Diagnostics",
            "Data and privacy",
            "Retention",
            "Export",
            "Delete existing research data",
            "No model hyperparameters are configured here.",
        ]
        for title in required {
            XCTAssertTrue(text.contains(title), "Missing \(title)")
        }
        XCTAssertFalse(text.contains("Learning rate"))
        XCTAssertFalse(text.contains("num_leaves"))
        XCTAssertFalse(text.contains("max_depth"))
    }

    private func chartArchive() -> AegisArchiveV1 {
        let record = ArchiveRecord(
            recordID: "record-1",
            originTimestampUTC: "2024-01-01T00:00:00Z",
            availabilityTimestampUTC: "2024-01-01T00:00:01Z",
            cgmHistory: [
                ArchiveGlucosePoint(timestampUTC: "2024-01-01T00:00:00Z", valueMgDl: 100, status: "ok"),
                ArchiveGlucosePoint(timestampUTC: "2024-01-01T00:05:00Z", valueMgDl: nil, status: "missing"),
            ],
            nativeForecasts: [
                ArchiveNativeForecast(
                    forecastID: "uam",
                    scenario: "UAM",
                    originTimestampUTC: "2024-01-01T00:00:00Z",
                    stepMinutes: 5,
                    valuesMgDl: [100, 108],
                    available: true,
                    metadata: ["timestamps_utc": "2024-01-01T00:00:00Z|2024-01-01T00:07:00Z"]
                ),
                ArchiveNativeForecast(
                    forecastID: "zt",
                    scenario: "ZT",
                    originTimestampUTC: "2024-01-01T00:00:00Z",
                    stepMinutes: 5,
                    valuesMgDl: [90],
                    available: true,
                    metadata: ["availability": "expired", "timestamps_utc": "2024-01-01T00:00:00Z"]
                ),
                ArchiveNativeForecast(
                    forecastID: "iob",
                    scenario: "IOB",
                    originTimestampUTC: "2024-01-01T00:00:00Z",
                    stepMinutes: 5,
                    valuesMgDl: [100],
                    available: true
                ),
            ],
            experimentalForecasts: [
                ArchiveExperimentalForecast(
                    modelID: "aegis-1",
                    artifactVersion: "v1",
                    featureContractVersion: "cgm.v1",
                    originTimestampUTC: "2024-01-01T00:00:00Z",
                    generatedAtUTC: "2024-01-01T00:00:01Z",
                    stepMinutes: 30,
                    pointMgDl: [100, 110],
                    quantiles: ["0.1": [90, 100], "0.9": [110, 120]],
                    eligible: true,
                    resourceMetrics: ["resident_memory_bytes": "unknown"]
                ),
                ArchiveExperimentalForecast(
                    modelID: "aegis-abstain",
                    artifactVersion: "v1",
                    featureContractVersion: "cgm.v1",
                    originTimestampUTC: "2024-01-01T00:00:00Z",
                    generatedAtUTC: "2024-01-01T00:00:01Z",
                    stepMinutes: nil,
                    pointMgDl: [999],
                    eligible: false,
                    abstentionReason: "not_eligible"
                ),
            ]
        )
        return AegisArchiveV1(
            archiveID: "chart",
            createdAtUTC: "2024-01-02T00:00:00Z",
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "test",
                controllerVersion: "test",
                deviceClass: "synthetic-host",
                synthetic: true
            ),
            records: [record],
            maturedOutcomes: [
                MaturedOutcome(
                    outcomeID: "out",
                    recordID: "record-1",
                    linkedAtUTC: "2024-01-01T02:00:00Z",
                    observations: [
                        MaturedObservation(timestampUTC: "2024-01-01T00:00:00Z", valueMgDl: 100, status: "ok"),
                        MaturedObservation(timestampUTC: "2024-01-01T00:30:00Z", valueMgDl: 110, status: "ok"),
                    ],
                    maturityStatus: "matured"
                ),
            ]
        )
    }

    private func sufficientArchive() -> AegisArchiveV1 {
        var observations: [MaturedObservation] = []
        for index in 0..<30 {
            let stamp = UTCTimestamp.addMinutes("2024-01-01T00:00:00Z", minutes: index) ?? ""
            observations.append(MaturedObservation(timestampUTC: stamp, valueMgDl: 101, status: "ok"))
        }
        func forecast(_ id: String, _ point: Double) -> ArchiveExperimentalForecast {
            ArchiveExperimentalForecast(
                modelID: id,
                artifactVersion: "v1",
                featureContractVersion: "cgm.v1",
                originTimestampUTC: "2024-01-01T00:00:00Z",
                generatedAtUTC: "2024-01-01T00:00:01Z",
                stepMinutes: 1,
                pointMgDl: Array(repeating: point, count: 30),
                quantiles: ["0.1": Array(repeating: point - 1, count: 30), "0.9": Array(repeating: point + 1, count: 30)],
                eligible: true
            )
        }
        let record = ArchiveRecord(
            recordID: "many",
            originTimestampUTC: "2024-01-01T00:00:00Z",
            availabilityTimestampUTC: "2024-01-01T00:00:01Z",
            cgmHistory: [],
            nativeForecasts: [],
            experimentalForecasts: [forecast("exact", 100), forecast("offset", 99)]
        )
        return AegisArchiveV1(
            archiveID: "many",
            createdAtUTC: "2024-01-02T00:00:00Z",
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "test",
                controllerVersion: "test",
                deviceClass: "synthetic-host",
                synthetic: true
            ),
            records: [record],
            maturedOutcomes: [
                MaturedOutcome(
                    outcomeID: "many-out",
                    recordID: "many",
                    linkedAtUTC: "2024-01-02T00:00:00Z",
                    observations: observations,
                    maturityStatus: "matured"
                ),
            ]
        )
    }
}
