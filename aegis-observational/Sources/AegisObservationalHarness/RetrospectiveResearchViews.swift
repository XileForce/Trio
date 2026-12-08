import Foundation

#if canImport(SwiftUI)
import AegisObservationalCore
import SwiftUI

public struct ForecastComparisonChartView: View {
    public let model: ForecastComparisonChartModel

    public init(model: ForecastComparisonChartModel) {
        self.model = model
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Record \(model.selectedRecordID ?? "none")")
                .font(.headline)
            ForEach(model.curves) { curve in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(curve.kind) \(curve.scenario ?? "") — \(curve.availabilityLabel)")
                        .font(.subheadline)
                    if curve.points.isEmpty {
                        Text("No plotted points.")
                            .font(.caption)
                    } else {
                        ForEach(curve.points) { point in
                            Text("\(point.timestampUTC)  \(point.valueText) mg/dL")
                                .font(.caption)
                        }
                    }
                }
            }
            if let mae = model.errorSummary.maeMgDl, let rmse = model.errorSummary.rmseMgDl {
                Text("Matched \(model.errorSummary.matchedPairs). MAE \(mae) mg/dL. RMSE \(rmse) mg/dL.")
                    .font(.caption)
            } else {
                Text("No exact-timestamp error pairs.")
                    .font(.caption)
            }
            Text(DeferredFifthCurve.notice)
                .font(.caption)
        }
    }
}

public struct HistoricalPerformanceDashboardView: View {
    public let model: HistoricalPerformanceDashboard

    public init(model: HistoricalPerformanceDashboard) {
        self.model = model
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Evidence \(model.evidenceSufficiency.rawValue)")
                .font(.headline)
            Text("Period \(model.evaluationPeriod.startUTC ?? "unknown") – \(model.evaluationPeriod.endUTC ?? "unknown")")
                .font(.caption)
            ForEach(model.rows, id: \.modelID) { row in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(row.modelID) \(row.artifactVersion)")
                        .font(.subheadline)
                    ForEach(row.horizons, id: \.horizonMinutes) { horizon in
                        Text("\(horizon.horizonMinutes) min MAE \(horizon.maeMgDl.map { String($0) } ?? "none") RMSE \(horizon.rmseMgDl.map { String($0) } ?? "none") n=\(horizon.comparedPairs)")
                            .font(.caption)
                    }
                    Text("Coverage \(row.coverage.map { String($0) } ?? "none"). Sufficiency \(row.evidenceSufficiency.rawValue).")
                        .font(.caption)
                }
            }
            ForEach(model.contextFindings, id: \.self) { finding in
                Text(finding)
                    .font(.caption)
            }
            Text("No model hyperparameters are configured here.")
                .font(.caption)
            Text(DeferredFifthCurve.notice)
                .font(.caption)
        }
    }
}
#endif
