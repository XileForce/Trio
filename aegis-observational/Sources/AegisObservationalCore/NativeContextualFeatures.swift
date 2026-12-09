import Foundation

public struct ContextualGlucose: Sendable, Equatable, Decodable {
    public var eventUTC: Int
    public var availableUTC: Int
    public var glucoseMgDl: Double
    public var localHour: Double
    public var dayOfWeek: Int

    private enum CodingKeys: String, CodingKey {
        case eventUTC = "event_utc"
        case availableUTC = "available_utc"
        case glucoseMgDl = "glucose_mgdl"
        case localHour = "local_hour"
        case dayOfWeek = "day_of_week"
    }
}

public struct ContextualInterval: Sendable, Equatable, Decodable {
    public var startUTC: Int
    public var endUTC: Int
    public var availableUTC: Int
    public var value: Double

    private enum CodingKeys: String, CodingKey {
        case startUTC = "start_utc"
        case endUTC = "end_utc"
        case availableUTC = "available_utc"
        case value
    }
}

public struct ContextualSleep: Sendable, Equatable, Decodable {
    public var startUTC: Int
    public var endUTC: Int
    public var availableUTC: Int
    public var category: String

    private enum CodingKeys: String, CodingKey {
        case startUTC = "start_utc"
        case endUTC = "end_utc"
        case availableUTC = "available_utc"
        case category
    }
}

public struct ContextualWorkout: Sendable, Equatable, Decodable {
    public var startUTC: Int
    public var endUTC: Int
    public var availableUTC: Int
    public var totalKcal: Double

    private enum CodingKeys: String, CodingKey {
        case startUTC = "start_utc"
        case endUTC = "end_utc"
        case availableUTC = "available_utc"
        case totalKcal = "total_kcal"
    }
}

public struct NativeContextualArchive: Sendable, Equatable, Decodable {
    public var cgm: [ContextualGlucose]
    public var heartRate: [ContextualInterval]
    public var steps: [ContextualInterval]
    public var activeEnergy: [ContextualInterval]
    public var sleep: [ContextualSleep]
    public var workouts: [ContextualWorkout]

    private enum CodingKeys: String, CodingKey {
        case cgm
        case heartRate = "heart_rate"
        case steps
        case activeEnergy = "active_energy"
        case sleep
        case workouts
    }
}

public enum NativeContextualFeatures {
    public static let names = [
        "bg_now",
        "bg_delta_5m",
        "bg_roc_15m",
        "bg_mean_30m",
        "hr_latest",
        "steps_1h",
        "active_kcal_30m",
        "sleep_mins_last_24h",
        "workout_elapsed_min",
        "local_hour_sin",
        "local_hour_cos",
        "dow_sin",
        "dow_cos",
    ]

    public static func row(archive: NativeContextualArchive, originUTC: Int) -> [Double] {
        var values = Array(repeating: Double.nan, count: names.count)
        let index = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, $0) })
        let glucose = visibleGlucose(archive.cgm, originUTC)
        if let last = glucose.last {
            let times = glucose.map(\.eventUTC)
            let readings = glucose.map(\.glucoseMgDl)
            values[index["bg_now"]!] = last.glucoseMgDl
            if let earlier = latestBefore(times, readings, originUTC - 300, tolerance: 180) {
                values[index["bg_delta_5m"]!] = last.glucoseMgDl - earlier
            }
            if let earlier = latestBefore(times, readings, originUTC - 900, tolerance: 240) {
                values[index["bg_roc_15m"]!] = (last.glucoseMgDl - earlier) / 15.0
            }
            let start = bisectLeft(times, originUTC - 1800)
            if readings.count - start >= 1 {
                let slice = readings[start...]
                let mean = slice.reduce(0.0, +) / Double(slice.count)
                values[index["bg_mean_30m"]!] = round9(mean)
            }
            let local = last.localHour + Double(originUTC - last.eventUTC) / 3600.0
            let localMod = positiveRemainder(local, 24.0)
            let dow = Double(last.dayOfWeek)
            values[index["local_hour_sin"]!] = sin(2.0 * Double.pi * localMod / 24.0)
            values[index["local_hour_cos"]!] = cos(2.0 * Double.pi * localMod / 24.0)
            values[index["dow_sin"]!] = sin(2.0 * Double.pi * dow / 7.0)
            values[index["dow_cos"]!] = cos(2.0 * Double.pi * dow / 7.0)
        }
        values[index["hr_latest"]!] = heartRate(archive.heartRate, originUTC)
        let stepSum = intervalSum(archive.steps, originUTC, searchPad: 10800 + 1800, windows: [3600, 10800])
        if stepSum.seen {
            values[index["steps_1h"]!] = stepSum.totals[0]
        }
        let energySum = intervalSum(
            archive.activeEnergy,
            originUTC,
            searchPad: 7200 + 1800,
            windows: [1800, 7200]
        )
        if energySum.seen {
            values[index["active_kcal_30m"]!] = energySum.totals[0]
        }
        values[index["sleep_mins_last_24h"]!] = sleepMinutes(archive.sleep, originUTC)
        values[index["workout_elapsed_min"]!] = workoutElapsed(archive.workouts, originUTC)
        return values
    }

    public static func trajectory(
        archive: NativeContextualArchive,
        originUTC: Int,
        independent: [CompiledLightweightModel],
        conditioned: CompiledLightweightModel,
        residual: [CompiledLightweightModel],
        weights: [[Double]]
    ) throws -> [Double] {
        let featureRow = row(archive: archive, originUTC: originUTC)
        guard featureRow.count == names.count,
              independent.count == 48,
              residual.count == 48,
              weights.count == 48
        else {
            throw LightweightModelError.bounds("trajectory")
        }
        var named = Dictionary(uniqueKeysWithValues: zip(names, featureRow))
        var output: [Double] = []
        output.reserveCapacity(48)
        for step in 0..<48 {
            guard weights[step].count == 3 else {
                throw LightweightModelError.bounds("ensemble_weights")
            }
            named["horizon_minutes"] = Double((step + 1) * 5)
            let heads = [independent[step], conditioned, residual[step]]
            var blend = 0.0
            for (offset, model) in heads.enumerated() {
                let ordered = try model.artifact.featureNames.map { name -> Double in
                    guard let value = named[name] else {
                        throw LightweightModelError.malformed("feature_name")
                    }
                    return value
                }
                let prediction = try model.predict(ordered)
                guard prediction.abstained == false, let point = prediction.pointMgDl else {
                    throw LightweightModelError.malformed(prediction.abstentionReason ?? "abstained")
                }
                blend += weights[step][offset] * point
            }
            output.append(blend)
        }
        return output
    }
}

private func positiveRemainder(_ value: Double, _ modulus: Double) -> Double {
    let remainder = value.truncatingRemainder(dividingBy: modulus)
    return remainder < 0 ? remainder + modulus : remainder
}

private func round9(_ value: Double) -> Double {
    (value * 1_000_000_000).rounded() / 1_000_000_000
}

private func bisectLeft(_ times: [Int], _ target: Int) -> Int {
    var lo = 0
    var hi = times.count
    while lo < hi {
        let mid = (lo + hi) / 2
        if times[mid] < target {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    return lo
}

private func bisectRight(_ times: [Int], _ target: Int) -> Int {
    var lo = 0
    var hi = times.count
    while lo < hi {
        let mid = (lo + hi) / 2
        if times[mid] <= target {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    return lo
}

private func latestBefore(
    _ times: [Int],
    _ values: [Double],
    _ target: Int,
    tolerance: Int
) -> Double? {
    guard times.isEmpty == false else { return nil }
    let pos = bisectRight(times, target)
    var best = tolerance + 1
    var chosen: Double?
    let last = times[times.count - 1]
    for cand in [pos - 1, pos] where cand >= 0 && cand < times.count && times[cand] <= last {
        let delta = abs(times[cand] - target)
        if delta < best {
            best = delta
            chosen = values[cand]
        }
    }
    return chosen
}

private func visibleGlucose(_ rows: [ContextualGlucose], _ cutoff: Int) -> [ContextualGlucose] {
    let ordered = rows.sorted { lhs, rhs in
        if lhs.eventUTC != rhs.eventUTC { return lhs.eventUTC < rhs.eventUTC }
        return lhs.availableUTC < rhs.availableUTC
    }
    let events = ordered.map(\.eventUTC)
    let lo = bisectLeft(events, cutoff - 86400)
    let hi = bisectRight(events, cutoff)
    return ordered[lo..<hi].filter { sample in
        sample.availableUTC >= 0 && sample.availableUTC <= cutoff
    }
}

private func intervalSum(
    _ rows: [ContextualInterval],
    _ cutoff: Int,
    searchPad: Int,
    windows: [Int]
) -> (seen: Bool, totals: [Double]) {
    let ordered = rows.sorted { lhs, rhs in
        if lhs.startUTC != rhs.startUTC { return lhs.startUTC < rhs.startUTC }
        return lhs.availableUTC < rhs.availableUTC
    }
    let starts = ordered.map(\.startUTC)
    let hi = bisectRight(starts, cutoff)
    let lo = bisectLeft(starts, cutoff - searchPad)
    var totals = Array(repeating: 0.0, count: windows.count)
    var seen = false
    let longest = windows.max() ?? 0
    for row in ordered[lo..<hi] {
        if row.availableUTC < 0 || row.availableUTC > cutoff || row.startUTC >= cutoff {
            continue
        }
        let effectiveEnd = min(row.endUTC, cutoff)
        let duration = max(1, row.endUTC - row.startUTC)
        for (index, window) in windows.enumerated() {
            let overlap = max(0, effectiveEnd - max(row.startUTC, cutoff - window))
            if overlap > 0 {
                totals[index] += row.value * (Double(overlap) / Double(duration))
                if window == longest {
                    seen = true
                }
            }
        }
    }
    return (seen, totals)
}

private func heartRate(_ rows: [ContextualInterval], _ cutoff: Int) -> Double {
    let ordered = rows.sorted { lhs, rhs in
        if lhs.startUTC != rhs.startUTC { return lhs.startUTC < rhs.startUTC }
        return lhs.availableUTC < rhs.availableUTC
    }
    let starts = ordered.map(\.startUTC)
    let hi = bisectRight(starts, cutoff)
    let lo = bisectLeft(starts, cutoff - 7200)
    var last = Double.nan
    var found = false
    for row in ordered[lo..<hi] where row.availableUTC >= 0 && row.availableUTC <= cutoff {
        last = row.value
        found = true
    }
    return found ? last : .nan
}

private func sleepMinutes(_ rows: [ContextualSleep], _ cutoff: Int) -> Double {
    let ordered = rows.sorted { lhs, rhs in
        if lhs.startUTC != rhs.startUTC { return lhs.startUTC < rhs.startUTC }
        return lhs.availableUTC < rhs.availableUTC
    }
    let starts = ordered.map(\.startUTC)
    let hi = bisectRight(starts, cutoff)
    let lo = bisectLeft(starts, cutoff - 2 * 86400)
    var minutes = 0.0
    var found = false
    for row in ordered[lo..<hi] {
        if row.availableUTC < 0 || row.availableUTC > cutoff || row.startUTC >= cutoff {
            continue
        }
        if row.category.contains("Asleep") == false {
            continue
        }
        let effectiveEnd = min(row.endUTC, cutoff)
        let overlap = max(0, effectiveEnd - max(row.startUTC, cutoff - 86400))
        if overlap > 0 {
            found = true
            minutes += Double(overlap) / 60.0
        }
    }
    return found ? minutes : .nan
}

private func workoutElapsed(_ rows: [ContextualWorkout], _ cutoff: Int) -> Double {
    let ordered = rows.sorted { lhs, rhs in
        if lhs.startUTC != rhs.startUTC { return lhs.startUTC < rhs.startUTC }
        return lhs.availableUTC < rhs.availableUTC
    }
    let starts = ordered.map(\.startUTC)
    let hi = bisectRight(starts, cutoff)
    let lo = bisectLeft(starts, cutoff - 7 * 86400)
    var elapsed = 0.0
    for row in ordered[lo..<hi] {
        if row.availableUTC < 0 || row.availableUTC > cutoff || row.startUTC >= cutoff {
            continue
        }
        if row.endUTC > cutoff {
            elapsed = Double(cutoff - row.startUTC) / 60.0
        }
    }
    return elapsed
}
