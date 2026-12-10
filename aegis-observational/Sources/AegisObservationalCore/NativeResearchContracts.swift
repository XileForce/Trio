import Foundation

public enum NativeResearchContractError: Error {
    case featureSchema, contextSchema, graphShape, arithmeticShape
}

public struct ResearchFeatureSchema: Equatable, Codable, Sendable {
    public let identity: String
    public let names: [String]
    public let units: [String]

    public init(identity: String, names: [String], units: [String]) throws {
        guard !identity.isEmpty, !names.isEmpty, Set(names).count == names.count,
              names.count == units.count, !names.contains(""), !units.contains("") else {
            throw NativeResearchContractError.featureSchema
        }
        self.identity = identity
        self.names = names
        self.units = units
    }

    public func validate(names supplied: [String], values: [Double?]) throws -> [Double?] {
        guard supplied == names, names.count == values.count else { throw NativeResearchContractError.featureSchema }
        return values.map { $0.flatMap { $0.isFinite ? $0 : nil } }
    }
}

public struct MaskedResearchInput: Sendable {
    let schema: ResearchFeatureSchema
    let rows: [[Double?]]

    public init(schema: ResearchFeatureSchema, names: [String], unmaskedRows: [[Double?]]) throws {
        guard unmaskedRows.allSatisfy({ $0.compactMap { $0 }.allSatisfy(\.isFinite) }) else {
            throw NativeResearchContractError.featureSchema
        }
        self.schema = schema
        self.rows = try unmaskedRows.map {
            try OfflineResearchPreparation.maskPrepared(schema: schema, names: names, values: $0)
        }
        guard names == schema.names else { throw NativeResearchContractError.featureSchema }
    }
}

public struct CausalResearchGlucose: Decodable, Sendable {
    public let event: Int
    public let available: Int
    public let glucose: Double
    public let priority: Int
    public let localHour: Double
    public let day: Int
    public let timeZoneShift: Bool
    public let offset: Int?
}

public enum NativeCausalResearchFeatures {
    public static func visible(_ records: [CausalResearchGlucose], cutoff: Int,
                               window: Int = 86_400) -> [CausalResearchGlucose] {
        let ordered = records.enumerated().filter {
            let row = $0.element
            return (cutoff - window...cutoff).contains(row.event) && row.available >= 0 && row.available <= cutoff
        }.sorted { ($0.element.event, $0.offset) < ($1.element.event, $1.offset) }
        var result: [CausalResearchGlucose] = []
        for (_, row) in ordered {
            if let last = result.last, row.event - last.event <= 150 {
                if row.priority < last.priority { result[result.count - 1] = row }
            } else {
                result.append(row)
            }
        }
        return result
    }

    public static let supported = [
        "bg_now", "cgm_age_sec", "bg_delta_5m", "bg_delta_15m", "bg_roc_5m", "bg_roc_15m",
        "bg_accel_15m", "bg_mean_30m", "bg_std_30m", "bg_min_60m", "bg_max_60m",
        "bg_mean_3h", "bg_std_3h", "bg_mean_24h", "bg_std_24h", "cgm_count_1h", "cgm_count_6h",
        "local_hour_sin", "local_hour_cos", "dow_sin", "dow_cos", "is_overnight_00_06", "is_tz_shift_recent_24h",
        "is_post_gap_warmup", "is_anomalous_jump",
    ]

    public static func row(_ records: [CausalResearchGlucose], cutoff: Int,
                           gapThreshold: Int = 7_200, warmupSteps: Int = 6) -> [String: Double] {
        let readings = visible(records, cutoff: cutoff)
        var row: [String: Double] = [
            "is_overnight_00_06": 0, "is_tz_shift_recent_24h": 0, "cgm_count_1h": 0, "cgm_count_6h": 0,
            "is_post_gap_warmup": 0, "is_anomalous_jump": 0,
        ]
        guard let last = readings.last else { return row }
        row["bg_now"] = last.glucose
        row["cgm_age_sec"] = Double(cutoff - last.event)
        func lag(_ seconds: Int, _ tolerance: Int) -> Double? {
            let target = cutoff - seconds
            return readings.filter { abs($0.event - target) <= tolerance }
                .min { abs($0.event - target) < abs($1.event - target) }?.glucose
        }
        if let value = lag(300, 180) {
            row["bg_delta_5m"] = last.glucose - value
            row["bg_roc_5m"] = (last.glucose - value) / 5
        }
        if let value = lag(900, 240) {
            row["bg_delta_15m"] = last.glucose - value
            row["bg_roc_15m"] = (last.glucose - value) / 15
            if let earlier = lag(1800, 300) { row["bg_accel_15m"] = (last.glucose - value) - (value - earlier) }
        }
        for (label, seconds) in [("30m", 1800), ("3h", 10800), ("24h", 86400)] {
            let sample = readings.filter { $0.event >= cutoff - seconds }.map(\.glucose)
            guard !sample.isEmpty else { continue }
            let mean = sample.reduce(0, +) / Double(sample.count)
            let std = sqrt(sample.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(sample.count))
            row["bg_mean_\(label)"] = (mean * 1e9).rounded() / 1e9
            row["bg_std_\(label)"] = (std * 1e9).rounded() / 1e9
        }
        let hour = (last.localHour + Double(cutoff - last.event) / 3600).truncatingRemainder(dividingBy: 24)
        row["local_hour_sin"] = sin(2 * .pi * hour / 24)
        row["local_hour_cos"] = cos(2 * .pi * hour / 24)
        row["dow_sin"] = sin(2 * .pi * Double(last.day) / 7)
        row["dow_cos"] = cos(2 * .pi * Double(last.day) / 7)
        row["is_overnight_00_06"] = hour < 6 ? 1 : 0
        row["is_tz_shift_recent_24h"] = readings.contains(where: \.timeZoneShift) ? 1 : 0
        let hourReadings = readings.filter { $0.event >= cutoff - 3600 }.map(\.glucose)
        row["cgm_count_1h"] = Double(hourReadings.count)
        row["bg_min_60m"] = hourReadings.min()
        row["bg_max_60m"] = hourReadings.max()
        row["cgm_count_6h"] = Double(readings.filter { $0.event >= cutoff - 21_600 }.count)
        let pairs = Array(zip(readings.dropFirst(), readings))
        row["is_post_gap_warmup"] = pairs.suffix(max(0, warmupSteps)).contains {
            $0.event - $1.event > gapThreshold
        } ? 1 : 0
        if let (new, old) = pairs.last {
            let minutes = Double(new.event - old.event) / 60
            row["is_anomalous_jump"] = minutes > 0 && minutes <= 15 && abs(new.glucose - old.glucose) / minutes > 5 ? 1 : 0
        }
        return row
    }
}

public enum ResearchContext288 {
    public static let names = [
        "glucose", "glucose_observed", "glucose_trend", "minutes_since_last_glucose",
        "hr", "hr_observed", "active_energy", "active_energy_observed", "steps", "steps_observed",
        "sleep", "sleep_observed", "workout_elapsed_min", "workout_observed", "tod_sin", "tod_cos",
        "dow_sin", "dow_cos", "circadian_observed",
    ]

    public struct Stats: Decodable, Sendable {
        public let center: Float
        public let scale: Float
        public let method: String
    }

    public static func pack(names supplied: [String], rows: [[Float?]], stats: [Stats]) throws -> [Float] {
        guard supplied == names, rows.count == 288, stats.count == names.count,
              rows.allSatisfy({ $0.count == names.count }) else { throw NativeResearchContractError.contextSchema }
        let flags: Set<Int> = [1, 5, 7, 9, 11, 13, 18]
        let partners = [0: 1, 4: 5, 6: 7, 8: 9, 10: 11, 12: 13]
        for index in stats.indices {
            let stat = stats[index]
            guard stat.center.isFinite, stat.scale.isFinite, stat.scale > 0,
                  flags.contains(index) ? (stat.method == "identity" && stat.center == 0 && stat.scale == 1) :
                    ["robust", "zscore"].contains(stat.method) else { throw NativeResearchContractError.contextSchema }
        }
        return try rows.flatMap { row -> [Float] in
            var values = [Float](repeating: 0, count: names.count)
            var masks = [Float](repeating: 1, count: names.count)
            for index in row.indices {
                if flags.contains(index) {
                    if let value = row[index] {
                        guard value == 0 || value == 1 else { throw NativeResearchContractError.contextSchema }
                        values[index] = value
                    }
                } else if let value = row[index], value.isFinite,
                          partners[index].map({ (row[$0] ?? 0) > 0.5 }) ?? true {
                    values[index] = (value - stats[index].center) / stats[index].scale
                    guard values[index].isFinite else { throw NativeResearchContractError.contextSchema }
                } else {
                    masks[index] = 0
                }
            }
            return values + masks
        }
    }

    public static func inverseMedian(_ tensor: [Double], center: Double, scale: Double) throws -> [Double?] {
        guard tensor.count == 48 * 3, center.isFinite, scale.isFinite, scale > 0 else {
            throw NativeResearchContractError.contextSchema
        }
        return stride(from: 1, to: tensor.count, by: 3).map { index in
            let value = tensor[index] * scale + center
            return value.isFinite ? value : nil
        }
    }
}
