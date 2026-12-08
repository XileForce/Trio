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
        enabledScenarios: Set<String> = ["IOB", "COB", "UAM", "ZT"]
    ) {
        self.originTimestampUTC = originTimestampUTC
        self.horizonMinutes = horizonMinutes
        self.modelID = modelID
        self.enabledScenarios = enabledScenarios
    }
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

    public static func build(archive: AegisArchiveV1, exploration: ComparisonExploration) -> ForecastComparisonChartModel {
        let record = archive.records.first { candidate in
            guard let origin = exploration.originTimestampUTC else { return true }
            return candidate.originTimestampUTC == origin
        }
        guard let record else {
            return empty(exploration: exploration, recordID: nil)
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
            guard let modelID = exploration.modelID else { return true }
            return forecast.modelID == modelID
        }
        for forecast in forecasts {
            curves.append(contentsOf: experimentalCurves(forecast, horizon: exploration.horizonMinutes))
        }
        curves.append(maturedCurve(archive.maturedOutcomes.filter { $0.recordID == record.recordID }))

        let points = curves.first { $0.kind == "aegis_point" }?.points ?? []
        let lower = curves.first { $0.kind == "aegis_lower" }?.points ?? []
        let upper = curves.first { $0.kind == "aegis_upper" }?.points ?? []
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
            dosingAdviceAuthorized: DeferredFifthCurve.dosingAdviceAuthorized
        )
    }

    private static func empty(exploration: ComparisonExploration, recordID: String?) -> ForecastComparisonChartModel {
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
            dosingAdviceAuthorized: false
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

    private static func experimentalCurves(_ forecast: ArchiveExperimentalForecast, horizon: Int?) -> [ComparisonCurve] {
        if forecast.eligible == false {
            return [
                ComparisonCurve(
                    id: "aegis-\(forecast.modelID)-abstained",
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
                    id: "aegis-\(forecast.modelID)-step",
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
                id: "aegis-\(forecast.modelID)-point",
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
                    id: "aegis-\(forecast.modelID)-lower",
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
                    id: "aegis-\(forecast.modelID)-upper",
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
                    id: "aegis-\(forecast.modelID)-uncertainty",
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

public struct ModelPerformanceRow: Equatable, Sendable {
    public let modelID: String
    public let artifactVersion: String
    public let horizons: [HorizonMetric]
    public let coverage: Double?
    public let calibration: [CalibrationPoint]
    public let evidenceSufficiency: EvidenceSufficiency
}

public struct HistoricalPerformanceDashboard: Equatable, Sendable {
    public let rows: [ModelPerformanceRow]
    public let evaluationPeriod: EvaluationPeriod
    public let evidenceSufficiency: EvidenceSufficiency
    public let contextFindings: [String]
    public let configuresMLHyperparameters: Bool
    public let deferredFifthCurve: String
    public let dosingAdviceAuthorized: Bool

    public static func build(archive: AegisArchiveV1) -> HistoricalPerformanceDashboard {
        var findings: [String] = ["No wearable context is present on aegis.archive.v1 records."]
        if archive.sourceProvenance.synthetic {
            findings.append("Archive source_provenance.synthetic is true; metrics are not clinical evidence.")
        }
        let anyAbstained = archive.records.contains { record in
            record.experimentalForecasts.contains { $0.eligible == false }
        }
        if anyAbstained {
            findings.append("One or more experimental forecasts abstained and were excluded from error metrics.")
        }
        let outcomesByRecord = Dictionary(grouping: archive.maturedOutcomes, by: \.recordID)
        var grouped: [String: (version: String, samples: [Sample])] = [:]
        var origins: [String] = []
        var stepUnknown = false
        for record in archive.records {
            origins.append(record.originTimestampUTC)
            let observations = (outcomesByRecord[record.recordID] ?? []).flatMap(\.observations)
            for forecast in record.experimentalForecasts {
                guard forecast.eligible, let step = forecast.stepMinutes, step > 0 else {
                    if forecast.eligible && forecast.stepMinutes == nil { stepUnknown = true }
                    continue
                }
                for (index, point) in forecast.pointMgDl.enumerated() {
                    guard let stamp = UTCTimestamp.addMinutes(forecast.originTimestampUTC, minutes: index * step) else { continue }
                    guard let observed = observations.first(where: { $0.timestampUTC == stamp && $0.status == "ok" }),
                          let actual = observed.valueMgDl
                    else { continue }
                    var quantiles: [String: Double] = [:]
                    for (key, values) in forecast.quantiles where index < values.count {
                        quantiles[key] = values[index]
                    }
                    let sample = Sample(
                        horizon: index * step,
                        error: point - actual,
                        actual: actual,
                        quantiles: quantiles
                    )
                    var bucket = grouped[forecast.modelID] ?? (forecast.artifactVersion, [])
                    bucket.samples.append(sample)
                    bucket.version = forecast.artifactVersion
                    grouped[forecast.modelID] = bucket
                }
            }
        }
        if stepUnknown {
            findings.append("A forecast with an unknown step was excluded rather than assumed to be five minutes.")
        }
        let rows = grouped.keys.sorted().map { modelID -> ModelPerformanceRow in
            let bucket = grouped[modelID]!
            let byHorizon = Dictionary(grouping: bucket.samples, by: \.horizon)
            let horizons = byHorizon.keys.sorted().map { horizon in
                let samples = byHorizon[horizon] ?? []
                let errors = samples.map { abs($0.error) }
                let mae = errors.reduce(0, +) / Double(errors.count)
                let rmse = (samples.map { $0.error * $0.error }.reduce(0, +) / Double(samples.count)).squareRoot()
                return HorizonMetric(horizonMinutes: horizon, maeMgDl: mae, rmseMgDl: rmse, comparedPairs: samples.count)
            }
            let coverage = coverageFraction(bucket.samples)
            let calibration = calibrationPoints(bucket.samples)
            let pairs = bucket.samples.count
            return ModelPerformanceRow(
                modelID: modelID,
                artifactVersion: bucket.version,
                horizons: horizons,
                coverage: coverage,
                calibration: calibration,
                evidenceSufficiency: pairs >= EvidenceSufficiency.minimumComparedPairs ? .sufficient : .insufficient
            )
        }
        let total = rows.reduce(0) { $0 + $1.horizons.reduce(0) { $0 + $1.comparedPairs } }
        let period = period(from: origins)
        return HistoricalPerformanceDashboard(
            rows: rows,
            evaluationPeriod: period,
            evidenceSufficiency: total >= EvidenceSufficiency.minimumComparedPairs ? .sufficient : .insufficient,
            contextFindings: findings,
            configuresMLHyperparameters: false,
            deferredFifthCurve: DeferredFifthCurve.status,
            dosingAdviceAuthorized: false
        )
    }

    private struct Sample {
        var horizon: Int
        var error: Double
        var actual: Double
        var quantiles: [String: Double]
    }

    private static func coverageFraction(_ samples: [Sample]) -> Double? {
        var matched = 0
        var covered = 0
        for sample in samples where sample.quantiles.count >= 2 {
            guard let low = sample.quantiles.values.min(), let high = sample.quantiles.values.max() else { continue }
            matched += 1
            if sample.actual >= low && sample.actual <= high { covered += 1 }
        }
        guard matched > 0 else { return nil }
        return Double(covered) / Double(matched)
    }

    private static func calibrationPoints(_ samples: [Sample]) -> [CalibrationPoint] {
        let keys = Set(samples.flatMap { $0.quantiles.keys }).sorted()
        return keys.compactMap { key in
            let paired = samples.compactMap { sample -> (Double, Double)? in
                guard let predicted = sample.quantiles[key] else { return nil }
                return (predicted, sample.actual)
            }
            guard paired.isEmpty == false else { return nil }
            let below = paired.filter { $0.1 <= $0.0 }.count
            return CalibrationPoint(
                quantile: key,
                empiricalFractionAtOrBelow: Double(below) / Double(paired.count),
                comparedPairs: paired.count
            )
        }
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
