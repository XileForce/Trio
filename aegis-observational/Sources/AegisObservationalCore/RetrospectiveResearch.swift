import Foundation

public enum DeferredFifthCurve {
    public static let status = "DEFERRED"
    public static let notice = "A fifth main-dashboard curve is deferred. This build has no live overlay, alert, widget, Live Activity, or dosing advice."
    public static let liveOverlayAuthorized = false
    public static let alertsAuthorized = false
    public static let widgetsAuthorized = false
    public static let liveActivitiesAuthorized = false
    public static let dosingAdviceAuthorized = false
}

public struct ComparisonExploration: Equatable, Sendable {
    public var originTimestampUTC: String?
    public var horizonMinutes: Int?
    public var modelID: String?
    public var enabledScenarios: Set<String>

    public init(
        originTimestampUTC: String? = nil,
        horizonMinutes: Int? = nil,
        modelID: String? = nil,
        artifactVersion: String? = nil,
        enabledScenarios: Set<String> = ["IOB", "COB", "UAM", "ZT"]
    ) {
        self.originTimestampUTC = originTimestampUTC
        self.horizonMinutes = horizonMinutes
        self.modelID = modelID
        self.artifactVersion = artifactVersion
        self.enabledScenarios = enabledScenarios
    }

    public var artifactVersion: String?
}

public enum CurveAvailability: String, Equatable, Sendable {
    case available
    case unavailable
    case expired
    case abstained
    case hidden
}

public enum TimestampSource: String, Equatable, Sendable {
    case original
    case derivedFromOriginAndStep
    case trajectoryTiming
    case none
}

public struct ChartPoint: Equatable, Sendable, Identifiable {
    public var id: String { timestampUTC + ":" + valueText }
    public let timestampUTC: String
    public let valueMgDl: Double?
    public let valueText: String

    public init(timestampUTC: String, valueMgDl: Double?) {
        self.timestampUTC = timestampUTC
        self.valueMgDl = valueMgDl
        if let valueMgDl {
            self.valueText = String(valueMgDl)
        } else {
            self.valueText = "missing"
        }
    }
}

public struct ComparisonCurve: Equatable, Sendable, Identifiable {
    public let id: String
    public let kind: String
    public let scenario: String?
    public let availability: CurveAvailability
    public let availabilityLabel: String
    public let timestampSource: TimestampSource
    public let originalTimestamps: [String]
    public let points: [ChartPoint]

    public init(
        id: String,
        kind: String,
        scenario: String?,
        availability: CurveAvailability,
        availabilityLabel: String,
        timestampSource: TimestampSource,
        originalTimestamps: [String],
        points: [ChartPoint]
    ) {
        self.id = id
        self.kind = kind
        self.scenario = scenario
        self.availability = availability
        self.availabilityLabel = availabilityLabel
        self.timestampSource = timestampSource
        self.originalTimestamps = originalTimestamps
        self.points = points
    }
}

public struct ChartErrorSummary: Equatable, Sendable {
    public let matchedPairs: Int
    public let maeMgDl: Double?
    public let rmseMgDl: Double?
}

public struct ChartCoverageSummary: Equatable, Sendable {
    public let matchedPairs: Int
    public let coverage: Double?
}

public enum ResearchEvidenceClass: String, Equatable, Sendable {
    case synthetic
    case personal
}

/// Provenance label for a retrospective archive.
/// A synthetic archive cannot be presented as personal research evidence.
public struct EvidenceProvenance: Equatable, Sendable {
    public let evidenceClass: ResearchEvidenceClass
    public let mayDisplayAsPersonalEvidence: Bool
    public let label: String

    public static func resolve(synthetic: Bool) -> EvidenceProvenance {
        if synthetic {
            return EvidenceProvenance(
                evidenceClass: .synthetic,
                mayDisplayAsPersonalEvidence: false,
                label: "Synthetic research archive. These results are not personal research evidence."
            )
        }
        return EvidenceProvenance(
            evidenceClass: .personal,
            mayDisplayAsPersonalEvidence: true,
            label: "Personal research archive. Offline observational comparison only."
        )
    }
}

public struct ForecastComparisonChartModel: Equatable, Sendable {
    public let selectedRecordID: String?
    public let curves: [ComparisonCurve]
    public let hiddenByToggle: [String]
    public let errorSummary: ChartErrorSummary
    public let coverageSummary: ChartCoverageSummary
    public let exploration: ComparisonExploration
    public let deferredFifthCurve: String
    public let liveOverlayAuthorized: Bool
    public let alertsAuthorized: Bool
    public let widgetsAuthorized: Bool
    public let liveActivitiesAuthorized: Bool
    public let dosingAdviceAuthorized: Bool
    /// Exact `shadow_prediction_meaning` carried by the archive. Empty when the archive omitted it.
    public let observationalFraming: String
    public let offlineReadOnly: Bool
    public let evidenceProvenance: EvidenceProvenance
    /// Origin of the selected archive record. Nil when exploration matches no record.
    public let forecastOriginUTC: String?

    public static func build(archive: AegisArchiveV1, exploration: ComparisonExploration) -> ForecastComparisonChartModel {
        let record = archive.records.first { candidate in
            guard let origin = exploration.originTimestampUTC else { return true }
            return candidate.originTimestampUTC == origin
        }
        let framing = archive.shadowPredictionMeaning ?? ""
        let provenance = EvidenceProvenance.resolve(synthetic: archive.sourceProvenance.synthetic)
        guard let record else {
            return empty(
                exploration: exploration,
                recordID: nil,
                framing: framing,
                provenance: provenance
            )
        }
        var curves: [ComparisonCurve] = []
        var hidden: [String] = []
        curves.append(cgmCurve(record.cgmHistory))

        let nativeScenarios = ["IOB", "COB", "UAM", "ZT"]
        var seenNative: Set<String> = []
        for forecast in record.nativeForecasts {
            if exploration.enabledScenarios.contains(forecast.scenario) == false {
                hidden.append(forecast.scenario)
                continue
            }
            seenNative.insert(forecast.scenario)
            curves.append(nativeCurve(forecast, horizon: exploration.horizonMinutes))
        }
        for scenario in nativeScenarios where exploration.enabledScenarios.contains(scenario) && seenNative.contains(scenario) == false {
            curves.append(
                ComparisonCurve(
                    id: "native-missing-\(scenario)",
                    kind: "native",
                    scenario: scenario,
                    availability: .unavailable,
                    availabilityLabel: "unavailable",
                    timestampSource: .none,
                    originalTimestamps: [],
                    points: []
                )
            )
        }

        let forecasts = record.experimentalForecasts.filter { forecast in
            if let modelID = exploration.modelID, forecast.modelID != modelID { return false }
            if let artifactVersion = exploration.artifactVersion, forecast.artifactVersion != artifactVersion { return false }
            return true
        }
        for forecast in forecasts {
            curves.append(contentsOf: experimentalCurves(forecast, horizon: exploration.horizonMinutes))
        }
        curves.append(maturedCurve(ArchiveChronology.completedOutcomes(archive).filter { $0.recordID == record.recordID }))

        let points = singleAvailableCurve(curves, kind: "aegis_point")
        let lower = singleAvailableCurve(curves, kind: "aegis_lower")
        let upper = singleAvailableCurve(curves, kind: "aegis_upper")
        let outcomes = curves.first { $0.kind == "matured" }?.points ?? []
        let error = errorSummary(predicted: points, observed: outcomes)
        let coverage = coverageSummary(lower: lower, upper: upper, observed: outcomes)
        return ForecastComparisonChartModel(
            selectedRecordID: record.recordID,
            curves: curves,
            hiddenByToggle: hidden,
            errorSummary: error,
            coverageSummary: coverage,
            exploration: exploration,
            deferredFifthCurve: DeferredFifthCurve.status,
            liveOverlayAuthorized: DeferredFifthCurve.liveOverlayAuthorized,
            alertsAuthorized: DeferredFifthCurve.alertsAuthorized,
            widgetsAuthorized: DeferredFifthCurve.widgetsAuthorized,
            liveActivitiesAuthorized: DeferredFifthCurve.liveActivitiesAuthorized,
            dosingAdviceAuthorized: DeferredFifthCurve.dosingAdviceAuthorized,
            observationalFraming: framing,
            offlineReadOnly: true,
            evidenceProvenance: provenance,
            forecastOriginUTC: record.originTimestampUTC
        )
    }

    /// Several co-stored model versions each have an available point curve.
    /// Error and coverage stay empty until exploration selects one version.
    private static func singleAvailableCurve(_ curves: [ComparisonCurve], kind: String) -> [ChartPoint] {
        let matches = curves.filter { $0.kind == kind && $0.availability == .available }
        guard matches.count == 1 else { return [] }
        return matches[0].points
    }

    private static func empty(
        exploration: ComparisonExploration,
        recordID: String?,
        framing: String,
        provenance: EvidenceProvenance
    ) -> ForecastComparisonChartModel {
        ForecastComparisonChartModel(
            selectedRecordID: recordID,
            curves: [],
            hiddenByToggle: [],
            errorSummary: ChartErrorSummary(matchedPairs: 0, maeMgDl: nil, rmseMgDl: nil),
            coverageSummary: ChartCoverageSummary(matchedPairs: 0, coverage: nil),
            exploration: exploration,
            deferredFifthCurve: DeferredFifthCurve.status,
            liveOverlayAuthorized: false,
            alertsAuthorized: false,
            widgetsAuthorized: false,
            liveActivitiesAuthorized: false,
            dosingAdviceAuthorized: false,
            observationalFraming: framing,
            offlineReadOnly: true,
            evidenceProvenance: provenance,
            forecastOriginUTC: nil
        )
    }

    private static func cgmCurve(_ history: [ArchiveGlucosePoint]) -> ComparisonCurve {
        let points = history.compactMap { point -> ChartPoint? in
            guard point.status == "ok", let value = point.valueMgDl else { return nil }
            return ChartPoint(timestampUTC: point.timestampUTC, valueMgDl: value)
        }
        return ComparisonCurve(
            id: "cgm",
            kind: "cgm",
            scenario: nil,
            availability: points.isEmpty ? .unavailable : .available,
            availabilityLabel: points.isEmpty ? "unavailable" : "available",
            timestampSource: .original,
            originalTimestamps: history.map(\.timestampUTC),
            points: points
        )
    }

    private static func nativeCurve(_ forecast: ArchiveNativeForecast, horizon: Int?) -> ComparisonCurve {
        if let timing = forecast.trajectoryTiming {
            return timedNativeCurve(forecast, timing: timing, horizon: horizon)
        }
        let explicit = forecast.metadata["timestamps_utc"]?.split(separator: "|").map(String.init) ?? []
        let expired = forecast.metadata["availability"] == "expired" || forecast.metadata["expired"] == "true"
        let original = explicit.isEmpty ? derived(origin: forecast.originTimestampUTC, step: forecast.stepMinutes, count: forecast.valuesMgDl.count) : explicit
        if forecast.available == false || expired {
            return ComparisonCurve(
                id: "native-\(forecast.forecastID)",
                kind: "native",
                scenario: forecast.scenario,
                availability: expired ? .expired : .unavailable,
                availabilityLabel: expired ? "expired" : "unavailable",
                timestampSource: explicit.isEmpty ? .none : .original,
                originalTimestamps: original,
                points: []
            )
        }
        guard forecast.stepMinutes != nil || explicit.isEmpty == false else {
            return ComparisonCurve(
                id: "native-\(forecast.forecastID)",
                kind: "native",
                scenario: forecast.scenario,
                availability: .unavailable,
                availabilityLabel: "step_unknown",
                timestampSource: .none,
                originalTimestamps: [],
                points: []
            )
        }
        let source: TimestampSource = explicit.isEmpty ? .derivedFromOriginAndStep : .original
        let stamps = explicit.isEmpty ? original : explicit
        var points: [ChartPoint] = []
        for (index, value) in forecast.valuesMgDl.enumerated() where index < stamps.count {
            if let horizon, let step = forecast.stepMinutes, index * step > horizon { continue }
            points.append(ChartPoint(timestampUTC: stamps[index], valueMgDl: value))
        }
        return ComparisonCurve(
            id: "native-\(forecast.forecastID)",
            kind: "native",
            scenario: forecast.scenario,
            availability: .available,
            availabilityLabel: "available",
            timestampSource: source,
            originalTimestamps: stamps,
            points: points
        )
    }

    private static func timedNativeCurve(
        _ forecast: ArchiveNativeForecast,
        timing: TrajectoryTiming,
        horizon: Int?
    ) -> ComparisonCurve {
        let expired = forecast.metadata["availability"] == "expired" || forecast.metadata["expired"] == "true"
        switch TrajectoryTimingResolver.resolve(timing) {
        case .unavailable:
            return ComparisonCurve(
                id: "native-\(forecast.forecastID)",
                kind: "native",
                scenario: forecast.scenario,
                availability: .unavailable,
                availabilityLabel: timing.convention == "unknown" ? "timing_unknown" : "timing_invalid",
                timestampSource: .none,
                originalTimestamps: [],
                points: []
            )
        case .timestamps(let stamps, let source):
            if forecast.available == false || expired {
                return ComparisonCurve(
                    id: "native-\(forecast.forecastID)",
                    kind: "native",
                    scenario: forecast.scenario,
                    availability: expired ? .expired : .unavailable,
                    availabilityLabel: expired ? "expired" : "unavailable",
                    timestampSource: source,
                    originalTimestamps: stamps,
                    points: []
                )
            }
            var points: [ChartPoint] = []
            for (index, value) in forecast.valuesMgDl.enumerated() where index < stamps.count {
                if let horizon, let minutes = UTCTimestamp.minutesBetween(forecast.originTimestampUTC, stamps[index]), minutes > horizon {
                    continue
                }
                points.append(ChartPoint(timestampUTC: stamps[index], valueMgDl: value))
            }
            if points.count > ResearchResourceLimits.maxChartPoints {
                points = Array(points.prefix(ResearchResourceLimits.maxChartPoints))
            }
            return ComparisonCurve(
                id: "native-\(forecast.forecastID)",
                kind: "native",
                scenario: forecast.scenario,
                availability: .available,
                availabilityLabel: "available",
                timestampSource: source,
                originalTimestamps: stamps,
                points: points
            )
        }
    }

    private static func experimentalCurveID(_ forecast: ArchiveExperimentalForecast, suffix: String) -> String {
        let key = ModelVersionKey.from(forecast)
        return [
            "aegis",
            key.modelID,
            key.artifactVersionOrHash,
            key.featureContractVersion,
            key.calibrationVersion,
            key.evaluationProtocol,
            suffix,
        ].joined(separator: "|")
    }

    private static func experimentalCurves(_ forecast: ArchiveExperimentalForecast, horizon: Int?) -> [ComparisonCurve] {
        if let timing = forecast.trajectoryTiming {
            return timedExperimentalCurves(forecast, timing: timing, horizon: horizon)
        }
        if forecast.eligible == false {
            return [
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "abstained"),
                    kind: "aegis_point",
                    scenario: nil,
                    availability: .abstained,
                    availabilityLabel: forecast.abstentionReason ?? "abstained",
                    timestampSource: .none,
                    originalTimestamps: [],
                    points: []
                ),
            ]
        }
        guard let step = forecast.stepMinutes else {
            return [
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "step"),
                    kind: "aegis_point",
                    scenario: nil,
                    availability: .unavailable,
                    availabilityLabel: "step_unknown",
                    timestampSource: .none,
                    originalTimestamps: [],
                    points: []
                ),
            ]
        }
        let stamps = derived(origin: forecast.originTimestampUTC, step: step, count: forecast.pointMgDl.count)
        var pointValues: [ChartPoint] = []
        for (index, value) in forecast.pointMgDl.enumerated() where index < stamps.count {
            if let horizon, index * step > horizon { continue }
            pointValues.append(ChartPoint(timestampUTC: stamps[index], valueMgDl: value))
        }
        var curves = [
            ComparisonCurve(
                id: experimentalCurveID(forecast, suffix: "point"),
                kind: "aegis_point",
                scenario: nil,
                availability: .available,
                availabilityLabel: "available",
                timestampSource: .derivedFromOriginAndStep,
                originalTimestamps: stamps,
                points: pointValues
            ),
        ]
        let quantileKeys = forecast.quantiles.keys.sorted()
        if quantileKeys.count >= 2 {
            var lowerPoints: [ChartPoint] = []
            var upperPoints: [ChartPoint] = []
            for (index, stamp) in stamps.enumerated() {
                if let horizon, index * step > horizon { continue }
                let band = quantileKeys.compactMap { forecast.quantiles[$0]?[safe: index] }
                guard let low = band.min(), let high = band.max() else { continue }
                lowerPoints.append(ChartPoint(timestampUTC: stamp, valueMgDl: low))
                upperPoints.append(ChartPoint(timestampUTC: stamp, valueMgDl: high))
            }
            curves.append(
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "lower"),
                    kind: "aegis_lower",
                    scenario: nil,
                    availability: .available,
                    availabilityLabel: "available",
                    timestampSource: .derivedFromOriginAndStep,
                    originalTimestamps: stamps,
                    points: lowerPoints
                )
            )
            curves.append(
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "upper"),
                    kind: "aegis_upper",
                    scenario: nil,
                    availability: .available,
                    availabilityLabel: "available",
                    timestampSource: .derivedFromOriginAndStep,
                    originalTimestamps: stamps,
                    points: upperPoints
                )
            )
        } else {
            curves.append(
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "uncertainty"),
                    kind: "aegis_uncertainty",
                    scenario: nil,
                    availability: .unavailable,
                    availabilityLabel: "uncertainty_unavailable",
                    timestampSource: .none,
                    originalTimestamps: [],
                    points: []
                )
            )
        }
        return curves
    }

    private static func timedExperimentalCurves(
        _ forecast: ArchiveExperimentalForecast,
        timing: TrajectoryTiming,
        horizon: Int?
    ) -> [ComparisonCurve] {
        if forecast.eligible == false {
            return [
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "abstained"),
                    kind: "aegis_point",
                    scenario: nil,
                    availability: .abstained,
                    availabilityLabel: forecast.abstentionReason ?? "abstained",
                    timestampSource: .none,
                    originalTimestamps: [],
                    points: []
                ),
            ]
        }
        switch TrajectoryTimingResolver.resolve(timing) {
        case .unavailable:
            return [
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "timing"),
                    kind: "aegis_point",
                    scenario: nil,
                    availability: .unavailable,
                    availabilityLabel: timing.convention == "unknown" ? "timing_unknown" : "timing_invalid",
                    timestampSource: .none,
                    originalTimestamps: [],
                    points: []
                ),
            ]
        case .timestamps(let stamps, let source):
            var pointValues: [ChartPoint] = []
            for (index, value) in forecast.pointMgDl.enumerated() where index < stamps.count {
                if let horizon, let minutes = UTCTimestamp.minutesBetween(forecast.originTimestampUTC, stamps[index]), minutes > horizon {
                    continue
                }
                pointValues.append(ChartPoint(timestampUTC: stamps[index], valueMgDl: value))
            }
            pointValues = Array(pointValues.prefix(ResearchResourceLimits.maxChartPoints))
            var curves = [
                ComparisonCurve(
                    id: experimentalCurveID(forecast, suffix: "point"),
                    kind: "aegis_point",
                    scenario: nil,
                    availability: .available,
                    availabilityLabel: "available",
                    timestampSource: source,
                    originalTimestamps: stamps,
                    points: pointValues
                ),
            ]
            if let pair = selectedQuantilePair(Array(forecast.quantiles.keys)) {
                var lowerPoints: [ChartPoint] = []
                var upperPoints: [ChartPoint] = []
                for (index, stamp) in stamps.enumerated() {
                    if let horizon, let minutes = UTCTimestamp.minutesBetween(forecast.originTimestampUTC, stamp), minutes > horizon {
                        continue
                    }
                    guard let low = forecast.quantiles[pair.0]?[safe: index],
                          let high = forecast.quantiles[pair.1]?[safe: index]
                    else { continue }
                    lowerPoints.append(ChartPoint(timestampUTC: stamp, valueMgDl: low))
                    upperPoints.append(ChartPoint(timestampUTC: stamp, valueMgDl: high))
                }
                curves.append(
                    ComparisonCurve(
                        id: experimentalCurveID(forecast, suffix: "lower"),
                        kind: "aegis_lower",
                        scenario: nil,
                        availability: .available,
                        availabilityLabel: "available",
                        timestampSource: source,
                        originalTimestamps: stamps,
                        points: Array(lowerPoints.prefix(ResearchResourceLimits.maxChartPoints))
                    )
                )
                curves.append(
                    ComparisonCurve(
                        id: experimentalCurveID(forecast, suffix: "upper"),
                        kind: "aegis_upper",
                        scenario: nil,
                        availability: .available,
                        availabilityLabel: "available",
                        timestampSource: source,
                        originalTimestamps: stamps,
                        points: Array(upperPoints.prefix(ResearchResourceLimits.maxChartPoints))
                    )
                )
            } else {
                curves.append(
                    ComparisonCurve(
                        id: experimentalCurveID(forecast, suffix: "uncertainty"),
                        kind: "aegis_uncertainty",
                        scenario: nil,
                        availability: .unavailable,
                        availabilityLabel: "uncertainty_unavailable",
                        timestampSource: .none,
                        originalTimestamps: [],
                        points: []
                    )
                )
            }
            return curves
        }
    }

    fileprivate static func selectedQuantilePair(_ keys: [String]) -> (String, String)? {
        let present = Set(keys)
        if present.contains("0.05"), present.contains("0.95") {
            return ("0.05", "0.95")
        }
        let numeric = keys.compactMap { key -> (String, Double)? in
            guard let value = Double(key), value.isFinite, value > 0, value < 1 else { return nil }
            return (key, value)
        }.sorted { $0.1 < $1.1 }
        guard numeric.count == 2 else { return nil }
        return (numeric[0].0, numeric[1].0)
    }

    private static func maturedCurve(_ outcomes: [MaturedOutcome]) -> ComparisonCurve {
        var points: [ChartPoint] = []
        var original: [String] = []
        for outcome in outcomes {
            for observation in outcome.observations {
                original.append(observation.timestampUTC)
                if observation.status == "ok", let value = observation.valueMgDl {
                    points.append(ChartPoint(timestampUTC: observation.timestampUTC, valueMgDl: value))
                }
            }
        }
        return ComparisonCurve(
            id: "matured",
            kind: "matured",
            scenario: nil,
            availability: points.isEmpty ? .unavailable : .available,
            availabilityLabel: points.isEmpty ? "unavailable" : "available",
            timestampSource: .original,
            originalTimestamps: original,
            points: points
        )
    }

    private static func derived(origin: String, step: Int?, count: Int) -> [String] {
        guard let step else { return [] }
        return (0..<count).compactMap { UTCTimestamp.addMinutes(origin, minutes: $0 * step) }
    }

    private static func errorSummary(predicted: [ChartPoint], observed: [ChartPoint]) -> ChartErrorSummary {
        let observedByTime = Dictionary(observed.map { ($0.timestampUTC, $0.valueMgDl) }, uniquingKeysWith: { first, _ in first })
        var errors: [Double] = []
        for point in predicted {
            guard let predictedValue = point.valueMgDl, let actual = observedByTime[point.timestampUTC] ?? nil else { continue }
            errors.append(abs(predictedValue - actual))
        }
        guard errors.isEmpty == false else {
            return ChartErrorSummary(matchedPairs: 0, maeMgDl: nil, rmseMgDl: nil)
        }
        let mae = errors.reduce(0, +) / Double(errors.count)
        let rmse = (errors.reduce(0) { $0 + $1 * $1 } / Double(errors.count)).squareRoot()
        return ChartErrorSummary(matchedPairs: errors.count, maeMgDl: mae, rmseMgDl: rmse)
    }

    private static func coverageSummary(
        lower: [ChartPoint],
        upper: [ChartPoint],
        observed: [ChartPoint]
    ) -> ChartCoverageSummary {
        guard lower.count == upper.count, lower.isEmpty == false else {
            return ChartCoverageSummary(matchedPairs: 0, coverage: nil)
        }
        let observedByTime = Dictionary(observed.compactMap { point -> (String, Double)? in
            guard let value = point.valueMgDl else { return nil }
            return (point.timestampUTC, value)
        }, uniquingKeysWith: { first, _ in first })
        var covered = 0
        var matched = 0
        for (low, high) in zip(lower, upper) where low.timestampUTC == high.timestampUTC {
            guard let actual = observedByTime[low.timestampUTC],
                  let lowValue = low.valueMgDl,
                  let highValue = high.valueMgDl
            else { continue }
            matched += 1
            if actual >= lowValue && actual <= highValue {
                covered += 1
            }
        }
        guard matched > 0 else { return ChartCoverageSummary(matchedPairs: 0, coverage: nil) }
        return ChartCoverageSummary(matchedPairs: matched, coverage: Double(covered) / Double(matched))
    }
}

public enum EvidenceSufficiency: String, Equatable, Sendable {
    case insufficient
    case sufficient
    public static let minimumComparedPairs = 30
    public static let minimumMaturedOutcomes = 30
    public static let minimumDistinctOrigins = 14
    public static let minimumCalendarDays = 14
    public static let minimumSpanDays = 14
}

public struct HorizonMetric: Equatable, Sendable {
    public let horizonMinutes: Int
    public let maeMgDl: Double?
    public let rmseMgDl: Double?
    public let comparedPairs: Int
}

public struct CalibrationPoint: Equatable, Sendable {
    public let quantile: String
    public let empiricalFractionAtOrBelow: Double
    public let comparedPairs: Int
}

public struct EvaluationPeriod: Equatable, Sendable {
    public let startUTC: String?
    public let endUTC: String?
}

public struct ModelVersionKey: Hashable, Equatable, Sendable {
    public let modelID: String
    public let artifactVersionOrHash: String
    public let featureContractVersion: String
    public let calibrationVersion: String
    public let evaluationProtocol: String

    public init(
        modelID: String,
        artifactVersionOrHash: String,
        featureContractVersion: String,
        calibrationVersion: String,
        evaluationProtocol: String
    ) {
        self.modelID = modelID
        self.artifactVersionOrHash = artifactVersionOrHash
        self.featureContractVersion = featureContractVersion
        self.calibrationVersion = calibrationVersion
        self.evaluationProtocol = evaluationProtocol
    }

    public static func from(_ forecast: ArchiveExperimentalForecast) -> ModelVersionKey {
        ModelVersionKey(
            modelID: forecast.modelID,
            artifactVersionOrHash: forecast.artifactVersion,
            featureContractVersion: forecast.featureContractVersion,
            calibrationVersion: forecast.calibrationVersion ?? "unspecified",
            evaluationProtocol: forecast.evaluationMode ?? "historical_replay"
        )
    }
}

public struct ModelPerformanceRow: Equatable, Sendable {
    public let modelID: String
    public let artifactVersion: String
    public let versionKey: ModelVersionKey
    public let horizons: [HorizonMetric]
    public let coverage: Double?
    public let calibration: [CalibrationPoint]
    public let evidenceSufficiency: EvidenceSufficiency
    public let maturedOutcomeCount: Int
    public let distinctOriginCount: Int
    public let distinctCalendarDayCount: Int
    public let observationSpanDays: Int
    public let nonAbstentionRate: Double
}

public struct ModelPerformanceSummary: Equatable, Sendable {
    public let modelID: String
    public let versionCount: Int
    public let evidenceSufficiency: EvidenceSufficiency
}

public struct HistoricalPerformanceDashboard: Equatable, Sendable {
    public let rows: [ModelPerformanceRow]
    public let modelSummaries: [ModelPerformanceSummary]
    public let evaluationPeriod: EvaluationPeriod
    public let evidenceSufficiency: EvidenceSufficiency
    public let contextFindings: [String]
    public let configuresMLHyperparameters: Bool
    public let deferredFifthCurve: String
    public let dosingAdviceAuthorized: Bool
    public let observationalFraming: String
    public let offlineReadOnly: Bool
    public let evidenceProvenance: EvidenceProvenance

    public static func build(archive: AegisArchiveV1) -> HistoricalPerformanceDashboard {
        let provenance = EvidenceProvenance.resolve(synthetic: archive.sourceProvenance.synthetic)
        var findings: [String] = ["No wearable context is present on aegis.archive.v1 records."]
        findings.append(provenance.label)
        if archive.sourceProvenance.synthetic {
            findings.append("Archive source_provenance.synthetic is true; metrics are not clinical evidence.")
        }
        let anyAbstained = archive.records.contains { record in
            record.experimentalForecasts.contains { $0.eligible == false }
        }
        if anyAbstained {
            findings.append("One or more experimental forecasts abstained and were excluded from error metrics.")
        }
        findings.append(contentsOf: ArchiveChronology.assess(archive).findings.map { "\($0.code): \($0.detail)" })
        let completed = ArchiveChronology.completedOutcomes(archive)
        let outcomesByRecord = Dictionary(grouping: completed, by: \.recordID)
        var grouped: [ModelVersionKey: VersionBucket] = [:]
        var origins: [String] = []
        var stepUnknown = false
        for record in archive.records {
            origins.append(record.originTimestampUTC)
            let observations = Dictionary(
                uniqueKeysWithValues: (outcomesByRecord[record.recordID] ?? [])
                    .flatMap(\.observations)
                    .filter { $0.status == "ok" && $0.valueMgDl != nil }
                    .map { ($0.timestampUTC, $0) }
            )
            let outcomeIDs = Set((outcomesByRecord[record.recordID] ?? []).map(\.outcomeID))
            for forecast in record.experimentalForecasts {
                let key = ModelVersionKey.from(forecast)
                var bucket = grouped[key] ?? VersionBucket(key: key)
                bucket.forecastCount += 1
                if forecast.eligible {
                    bucket.eligibleCount += 1
                }
                bucket.origins.insert(forecast.originTimestampUTC)
                if let day = UTCTimestamp.calendarDay(forecast.originTimestampUTC) {
                    bucket.days.insert("\(day.0)-\(day.1)-\(day.2)")
                }
                bucket.outcomeIDs.formUnion(outcomeIDs)
                grouped[key] = bucket
                guard forecast.eligible else { continue }
                let resolved = resolvedForecastStamps(forecast)
                if resolved.unknownStep {
                    stepUnknown = true
                    continue
                }
                guard let stamps = resolved.stamps else { continue }
                let pair = ForecastComparisonChartModel.selectedQuantilePair(Array(forecast.quantiles.keys))
                for (index, point) in forecast.pointMgDl.enumerated() where index < stamps.count {
                    let stamp = stamps[index]
                    if ArchiveChronology.prospectivePairAllowed(forecast: forecast, observationTimestamp: stamp) == false {
                        continue
                    }
                    guard let observed = observations[stamp], let actual = observed.valueMgDl else { continue }
                    var quantiles: [String: Double] = [:]
                    for (name, values) in forecast.quantiles where index < values.count {
                        quantiles[name] = values[index]
                    }
                    let horizon = UTCTimestamp.minutesBetween(forecast.originTimestampUTC, stamp) ?? (index * (forecast.stepMinutes ?? 0))
                    var current = grouped[key] ?? bucket
                    current.absorb(
                        horizon: horizon,
                        error: point - actual,
                        actual: actual,
                        quantiles: quantiles,
                        pair: pair
                    )
                    grouped[key] = current
                }
            }
        }
        if stepUnknown {
            findings.append("A forecast with an unknown step was excluded rather than assumed to be five minutes.")
        }
        let rows = grouped.keys.sorted { lhs, rhs in
            if lhs.modelID != rhs.modelID { return lhs.modelID < rhs.modelID }
            if lhs.artifactVersionOrHash != rhs.artifactVersionOrHash {
                return lhs.artifactVersionOrHash < rhs.artifactVersionOrHash
            }
            if lhs.featureContractVersion != rhs.featureContractVersion {
                return lhs.featureContractVersion < rhs.featureContractVersion
            }
            if lhs.calibrationVersion != rhs.calibrationVersion {
                return lhs.calibrationVersion < rhs.calibrationVersion
            }
            return lhs.evaluationProtocol < rhs.evaluationProtocol
        }.map { key in
            grouped[key]!.row()
        }
        let summaries = Dictionary(grouping: rows, by: \.modelID).keys.sorted().map { modelID in
            let versions = rows.filter { $0.modelID == modelID }
            let sufficient = versions.contains { $0.evidenceSufficiency == .sufficient }
            return ModelPerformanceSummary(
                modelID: modelID,
                versionCount: versions.count,
                evidenceSufficiency: sufficient ? .sufficient : .insufficient
            )
        }
        let period = period(from: origins)
        let anySufficient = rows.contains { $0.evidenceSufficiency == .sufficient }
        return HistoricalPerformanceDashboard(
            rows: rows,
            modelSummaries: summaries,
            evaluationPeriod: period,
            evidenceSufficiency: anySufficient ? .sufficient : .insufficient,
            contextFindings: findings,
            configuresMLHyperparameters: false,
            deferredFifthCurve: DeferredFifthCurve.status,
            dosingAdviceAuthorized: false,
            observationalFraming: archive.shadowPredictionMeaning ?? "",
            offlineReadOnly: true,
            evidenceProvenance: provenance
        )
    }

    private struct HorizonAccumulator {
        var count = 0
        var absoluteSum = 0.0
        var squaredSum = 0.0
        var below: [String: Int] = [:]
        var paired: [String: Int] = [:]
    }

    private struct VersionBucket {
        var key: ModelVersionKey
        var horizons: [Int: HorizonAccumulator] = [:]
        var coverageMatched = 0
        var coverageCovered = 0
        var origins: Set<String> = []
        var days: Set<String> = []
        var outcomeIDs: Set<String> = []
        var forecastCount = 0
        var eligibleCount = 0

        mutating func absorb(
            horizon: Int,
            error: Double,
            actual: Double,
            quantiles: [String: Double],
            pair: (String, String)?
        ) {
            var accumulator = horizons[horizon] ?? HorizonAccumulator()
            accumulator.count += 1
            accumulator.absoluteSum += abs(error)
            accumulator.squaredSum += error * error
            for (name, predicted) in quantiles {
                accumulator.paired[name, default: 0] += 1
                if actual <= predicted {
                    accumulator.below[name, default: 0] += 1
                }
            }
            horizons[horizon] = accumulator
            if let pair, let low = quantiles[pair.0], let high = quantiles[pair.1] {
                coverageMatched += 1
                if actual >= low && actual <= high {
                    coverageCovered += 1
                }
            }
        }

        func row() -> ModelPerformanceRow {
            let metrics = horizons.keys.sorted().map { horizon in
                let accumulator = horizons[horizon]!
                let mae = accumulator.absoluteSum / Double(accumulator.count)
                let rmse = (accumulator.squaredSum / Double(accumulator.count)).squareRoot()
                return HorizonMetric(
                    horizonMinutes: horizon,
                    maeMgDl: mae,
                    rmseMgDl: rmse,
                    comparedPairs: accumulator.count
                )
            }
            var calibrationKeys: Set<String> = []
            for accumulator in horizons.values {
                calibrationKeys.formUnion(accumulator.paired.keys)
            }
            let calibration = calibrationKeys.sorted().map { name in
                var below = 0
                var paired = 0
                for accumulator in horizons.values {
                    below += accumulator.below[name] ?? 0
                    paired += accumulator.paired[name] ?? 0
                }
                return CalibrationPoint(
                    quantile: name,
                    empiricalFractionAtOrBelow: paired == 0 ? 0 : Double(below) / Double(paired),
                    comparedPairs: paired
                )
            }
            let coverage = coverageMatched == 0 ? nil : Double(coverageCovered) / Double(coverageMatched)
            let rate = forecastCount == 0 ? 0 : Double(eligibleCount) / Double(forecastCount)
            return ModelPerformanceRow(
                modelID: key.modelID,
                artifactVersion: key.artifactVersionOrHash,
                versionKey: key,
                horizons: metrics,
                coverage: coverage,
                calibration: calibration,
                evidenceSufficiency: evidence(nonAbstentionRate: rate),
                maturedOutcomeCount: outcomeIDs.count,
                distinctOriginCount: origins.count,
                distinctCalendarDayCount: days.count,
                observationSpanDays: spanDays(),
                nonAbstentionRate: rate
            )
        }

        private func evidence(nonAbstentionRate: Double) -> EvidenceSufficiency {
            guard origins.count >= 14,
                  days.count >= 14,
                  outcomeIDs.count >= EvidenceSufficiency.minimumMaturedOutcomes,
                  nonAbstentionRate >= 0.8,
                  spanDays() >= 14
            else { return .insufficient }
            return .sufficient
        }

        private func spanDays() -> Int {
            let ordered = origins.sorted { UTCTimestamp.compare($0, $1) == .orderedAscending }
            guard let first = ordered.first, let last = ordered.last,
                  let minutes = UTCTimestamp.minutesBetween(first, last)
            else { return 0 }
            return minutes / (60 * 24)
        }
    }

    private static func resolvedForecastStamps(
        _ forecast: ArchiveExperimentalForecast
    ) -> (stamps: [String]?, unknownStep: Bool) {
        if let timing = forecast.trajectoryTiming {
            switch TrajectoryTimingResolver.resolve(timing) {
            case .unavailable:
                return (nil, false)
            case .timestamps(let stamps, _):
                return (stamps, false)
            }
        }
        guard let step = forecast.stepMinutes, step > 0 else {
            return (nil, forecast.eligible)
        }
        let stamps = (0..<forecast.pointMgDl.count).compactMap {
            UTCTimestamp.addMinutes(forecast.originTimestampUTC, minutes: $0 * step)
        }
        return (stamps, false)
    }

    private static func period(from origins: [String]) -> EvaluationPeriod {
        let ordered = origins.sorted { lhs, rhs in
            UTCTimestamp.compare(lhs, rhs) == .orderedAscending
        }
        return EvaluationPeriod(startUTC: ordered.first, endUTC: ordered.last)
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? {
        guard index >= 0, index < count else { return nil }
        return self[index]
    }
}
