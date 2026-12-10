import Foundation

public struct OfflineResearchPreparation: Decodable, Sendable {
    public struct Sample: Decodable, Sendable {
        public let kind: String
        public let start: Int
        public let end: Int
        public let available: Int
        public let value: Double
        public let category: String
    }

    public let glucose: [CausalResearchGlucose]
    public let wearables: [Sample]
    public let workouts: [Sample]
    public let manual: [Sample]

    public static let additionalNames = [
        "hr_latest", "hr_mean_30m", "hr_mean_2h", "active_kcal_30m", "active_kcal_2h", "steps_1h", "steps_3h",
        "workout_active_flag", "workout_elapsed_min", "workout_kcal_so_far", "mins_since_last_workout_end",
        "hrv_latest_ms", "rhr_latest_bpm", "exercise_mins_30m", "sleep_mins_last_24h", "hours_since_sleep_end",
        "watch_worn_flag", "sleep_available_flag", "manual_high_fat_meal_3h", "manual_alcohol_6h",
        "manual_illness_24h", "manual_unknown_flag",
    ]

    static let meal = Set(["carbs_g_1h", "carbs_g_3h", "carbs_g_6h", "fat_g_3h", "protein_g_3h", "cob_g", "carb_activity_g_min"])
    static let insulin = Set([
        "basal_u_30m", "basal_u_2h", "basal_u_6h", "bolus_u_30m", "bolus_u_2h", "bolus_u_6h", "mins_since_last_bolus",
        "iob_u", "insulin_activity_u_min", "est_bgi_5m", "est_bgi_15m", "est_bgi_30m", "est_bgi_60m",
        "est_pkpd_delta_15m", "est_pkpd_delta_30m", "est_pkpd_delta_60m",
    ])

    public static func maskPrepared(schema: ResearchFeatureSchema, names: [String], values: [Double?]) throws -> [Double?] {
        let row = try schema.validate(names: names, values: values)
        let hideMeal = names.firstIndex(of: "mins_since_last_carb").map { (row[$0] ?? .infinity) >= 998 } ?? false
        let hideInsulin = names.firstIndex(of: "insulin_coverage_code").map { (row[$0] ?? -.infinity) < 2 } ?? false
        return zip(names, row).map { name, value in
            (hideMeal && meal.contains(name)) || (hideInsulin && insulin.contains(name)) ? nil : value
        }
    }

    public func features(cutoff t: Int) -> [String: Double] {
        var row = NativeCausalResearchFeatures.row(glucose, cutoff: t)
        var watch = false
        let series = Dictionary(grouping: Self.ordered(wearables), by: \.kind)
        func visible(_ sample: Sample) -> Bool { sample.available >= 0 && sample.available <= t }
        let hr = (series["hr"] ?? []).filter { visible($0) && (t-7200...t).contains($0.start) }
        if let last = hr.last {
            row["hr_latest"] = last.value
            row["hr_mean_2h"] = Self.mean(hr)
            row["hr_mean_30m"] = Self.mean(hr.filter { $0.start >= t - 1800 })
            watch = true
        }
        for (kind, name, fallback) in [("hrv", "hrv_latest_ms", 39), ("resting", "rhr_latest_bpm", 19)] {
            let stream = series[kind] ?? []
            let past = stream.filter { $0.start <= t }
            let monotonic = stream.allSatisfy { $0.available >= 0 } &&
                zip(stream, stream.dropFirst()).allSatisfy { $0.available <= $1.available }
            row[name] = past.suffix(monotonic ? fallback + 1 : fallback).last(where: visible)?.value
        }
        for (kind, short, long, small, large) in [
            ("energy", "active_kcal_30m", "active_kcal_2h", 1800, 7200),
            ("steps", "steps_1h", "steps_3h", 3600, 10800),
            ("exercise", "exercise_mins_30m", "exercise_mins_30m", 1800, 1800),
        ] {
            let selected = (series[kind] ?? []).filter { visible($0) && $0.start < t && $0.start >= t - large - 1800 }
            let wide = Self.total(selected, from: t - large, to: t)
            if let wide {
                row[long] = wide
                row[short] = Self.total(selected, from: t - small, to: t) ?? 0
                if kind != "steps" { watch = true }
            }
        }
        row["watch_worn_flag"] = watch ? 1 : 0
        row["workout_active_flag"] = 0
        row["workout_elapsed_min"] = 0
        row["workout_kcal_so_far"] = 0
        row["mins_since_last_workout_end"] = 9999
        let workout = Self.ordered(workouts).filter { visible($0) && $0.start >= t - 604800 && $0.start < t }
        let active = workout.filter { $0.end > t }
        if let last = active.last {
            row["workout_active_flag"] = 1
            row["workout_elapsed_min"] = Double(t - last.start) / 60
            row["mins_since_last_workout_end"] = 0
            if let kcal = active.last(where: { $0.value.isFinite }) {
                row["workout_kcal_so_far"] = kcal.value * Double(t-kcal.start) / Double(kcal.end-kcal.start)
            }
        } else if let end = workout.map(\.end).max() {
            row["mins_since_last_workout_end"] = Double(t - end) / 60
        }
        let asleep = (series["sleep"] ?? []).filter {
            visible($0) && $0.start < t && $0.start >= t - 172800 && $0.category.contains("Asleep")
        }
        let mins = asleep.reduce(0) { $0 + Self.overlap($1, from: t-86400, to: t) }
        row["sleep_available_flag"] = mins > 0 ? 1 : 0
        if mins > 0, let end = asleep.map({ min($0.end, t) }).max() {
            row["sleep_mins_last_24h"] = Double(mins) / 60
            row["hours_since_sleep_end"] = Double(t - end) / 3600
        }
        let notes = Self.ordered(manual).filter { visible($0) && (t-86400...t).contains($0.start) }
        row["manual_unknown_flag"] = notes.isEmpty ? 1 : 0
        for (kind, name, window) in [("high_fat_meal","manual_high_fat_meal_3h",10800),
            ("alcohol","manual_alcohol_6h",21600), ("illness","manual_illness_24h",86400)] {
            row[name] = notes.last(where: { $0.kind == kind && $0.start >= t-window })?.value
        }
        return row
    }

    public func context(cutoff: Int, length: Int = 288) throws -> [[Float?]] {
        guard length == 288 else { throw NativeResearchContractError.contextSchema }
        let first = cutoff - (length-1)*300
        let glucose = NativeCausalResearchFeatures.visible(glucose, cutoff: cutoff, window: length*300+600)
        var bins: [Int: Double] = [:]
        for sample in glucose where sample.event > first - 300 {
            bins[(sample.event-first+299)/300] = sample.glucose
        }
        let offsets = self.glucose.enumerated().filter {
            $0.element.available >= 0 && $0.element.available <= cutoff && $0.element.event <= cutoff && $0.element.offset != nil
        }.sorted { ($0.element.event, $0.offset) < ($1.element.event, $1.offset) }.map(\.element)
        let wear = Dictionary(grouping: Self.ordered(wearables).filter { $0.available >= 0 && $0.available <= cutoff }, by: \.kind)
        let work = Self.ordered(workouts).filter { $0.available >= 0 && $0.available <= cutoff }
        let energy = (wear["energy"] ?? []).filter { $0.end <= cutoff }
        let steps = (wear["steps"] ?? []).filter { $0.end <= cutoff }
        var seenSleep = Set<SleepInterval>()
        let sleep = (wear["sleep"] ?? []).filter { $0.category.contains("Asleep") && $0.end <= cutoff &&
            seenSleep.insert(SleepInterval(start: $0.start, end: $0.end, available: $0.available, category: $0.category)).inserted }
        var previous: (Int, Float)?
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0)!
        return (0..<length).map { index in
            let t = first + index*300
            let value = bins[index].map(Float.init)
            let trend: Float?
            if let value {
                trend = previous.map { Float((Double(value) - Double($0.1)) / Double((index-$0.0)*5)) }
                previous = (index, value)
            } else { trend = nil }
            let age = previous.map { Float((index-$0.0)*5) }
            let hr = wear["hr"]?.last { (t-299...t).contains($0.start) }.map { Float($0.value) }
            let ae = Self.total(energy, from: t-300, to: t).map(Float.init)
            let st = Self.total(steps, from: t-300, to: t).map(Float.init)
            let sl = sleep.reduce(0) { $0 + Self.overlap($1, from: t-300, to: t) }
            let w = work.last { $0.start <= t && $0.end > t }.map { Float(Double(t-$0.start)/60) }
            let hasWorkout = w != nil || work.contains { $0.end <= t }
            var clock = Array<Float?>(repeating: nil, count: 4)
            if let offset = offsets.last(where: { $0.event <= t })?.offset {
                let date = Date(timeIntervalSince1970: Double(t+offset*60))
                let part = calendar.dateComponents([.hour,.minute,.second,.weekday], from: date)
                let hour = Double(part.hour ?? 0) + Double(part.minute ?? 0)/60 + Double(part.second ?? 0)/3600
                let day = Double(((part.weekday ?? 1) + 5) % 7)
                clock = [sin(2 * .pi * hour / 24), cos(2 * .pi * hour / 24),
                         sin(2 * .pi * day / 7), cos(2 * .pi * day / 7)].map { Float($0) }
            }
            return [value, value == nil ? 0 : 1, trend, age, hr, hr == nil ? 0 : 1,
                ae, ae == nil ? 0 : 1, st, st == nil ? 0 : 1, sl == 0 ? nil : Float(Double(sl)/60), sl == 0 ? 0 : 1,
                w, hasWorkout ? 1 : 0] + clock + [clock[0] == nil ? 0 : 1]
        }
    }

    private struct SleepInterval: Hashable {
        let start: Int
        let end: Int
        let available: Int
        let category: String
    }

    private static func ordered(_ samples: [Sample]) -> [Sample] {
        samples.enumerated().sorted { ($0.element.start, $0.offset) < ($1.element.start, $1.offset) }.map(\.element)
    }

    private static func mean(_ samples: [Sample]) -> Double? {
        guard !samples.isEmpty else { return nil }
        return (samples.reduce(0) { $0 + $1.value } / Double(samples.count) * 1e9).rounded() / 1e9
    }

    private static func overlap(_ sample: Sample, from: Int, to: Int) -> Int {
        max(0, min(sample.end, to) - max(sample.start, from))
    }

    private static func total(_ samples: [Sample], from: Int, to: Int) -> Double? {
        var value: Double?
        for sample in samples {
            let duration = overlap(sample, from: from, to: to)
            if duration > 0 { value = (value ?? 0) + sample.value * (Double(duration)/Double(max(1,sample.end-sample.start))) }
        }
        return value
    }
}
