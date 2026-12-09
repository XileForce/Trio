import Foundation

/// Shared Phase 2G evidence contract.
///
/// The same synthetic fixtures are scored here and in
/// `scripts/evidence_contract.py`. An accepted row is not personal evidence
/// and does not pass Gate 1C. This type does not start a study or read a
/// weight file.
enum EvidenceContract {
    static let schemaVersion = "aegis.evidence.v1"
    static let contractVersion = "phase2g.shared_evidence.v1"
    static let pending = "PROSPECTIVE_VALIDATION_PENDING"
    static let requiredConsent = "granted_for_observational_research_only"
    static let generationDelayPolicy = "score_only_after_outcome_available_strictly_after_generation"
    static let architecture = "lstm_typed_step_v1"
    static let contextSteps = 288
    static let rejectedContext = 144
    static let channels = 19
    static let observationMasks = 19
    static let packedWidth = 38
    static let horizonSteps = 48
    static let parameters = 31177
    static let stepMinutes = 5
    static let weights = "synthetic"
    static let classOrder = [
        "genuine_prospective",
        "post_freeze_replay",
        "previously_inspected_historical_replay",
    ]
    static let epochKeys = [
        "architecture",
        "channels",
        "context_steps",
        "epoch_id",
        "horizon_steps",
        "observation_masks",
        "packed_width",
        "parameters",
        "step_minutes",
        "weights",
    ]

    static func evaluate(archive: [String: Any], archiveBytes: Int) -> EvidenceReport {
        if let reason = structuralProblem(archive) {
            return reject(reason)
        }
        if let reason = authorizationProblem(archive) {
            return reject(reason)
        }
        guard let freeze = clock(archive["freeze_utc"] ?? NSNull()),
              let inspected = clock(archive["last_inspected_origin_utc"] ?? NSNull()),
              !isAfter(inspected, freeze)
        else {
            return reject("prospective_mechanics")
        }
        guard let records = jsonArray(archive["records"] ?? NSNull()), !records.isEmpty else {
            return reject("malformed")
        }
        if let reason = limitProblem(archive, count: records.count, archiveBytes: archiveBytes) {
            return reject(reason)
        }
        if let reason = exportProblem(archive["epoch"] ?? NSNull()) {
            return reject(reason)
        }
        guard let epoch = jsonObject(archive["epoch"] ?? NSNull()) else {
            return reject("malformed")
        }
        let digest = epochSHA256(epoch)
        guard let claimed = archive["epoch_sha256"] as? String, claimed == digest else {
            return reject("artifact_identity_mismatch")
        }
        let horizon = horizonMinutes(archive)
        if let reason = horizon.problem {
            return reject(reason)
        }
        for record in records {
            if let reason = recordProblem(
                record,
                horizon: horizon.minutes,
                epochSHA: digest,
                freeze: freeze,
                lastInspected: inspected
            ) {
                return reject(reason)
            }
        }
        var report = accept()
        applyScores(&report, records: records)
        return report
    }

    static func epochIdentityText(_ epoch: [String: Any]) -> String {
        epochKeys.map { key in
            "\(key)=\(epochScalar(epoch[key] ?? NSNull()))"
        }.joined(separator: "\n") + "\n"
    }

    static func epochSHA256(_ epoch: [String: Any]) -> String {
        sha256(epochIdentityText(epoch))
    }

    static func forecastIdentityText(_ record: [String: Any]) -> String {
        let flags = (jsonArray(record["abstain"] ?? NSNull()) ?? []).map { value in
            jsonBool(value) == true ? "1" : "0"
        }.joined(separator: ",")
        let lines = [
            "abstain=\(flags)",
            "availability=\(record["availability"] as? String ?? "")",
            "canonical_id=\(record["canonical_id"] as? String ?? "")",
            "origin_utc=\(record["origin_utc"] as? String ?? "")",
            "point=\(cellList(record["point_mg_dl"] ?? NSNull()))",
            "q05=\(cellList(record["q05_mg_dl"] ?? NSNull()))",
            "q95=\(cellList(record["q95_mg_dl"] ?? NSNull()))",
        ]
        return lines.joined(separator: "\n") + "\n"
    }

    static func forecastSHA256(_ record: [String: Any]) -> String {
        sha256(forecastIdentityText(record))
    }
}

struct EvidenceClassScore: Equatable, Sendable {
    var scoredCells: Int
    var absoluteErrorSum: Int
}

struct EvidenceDisposition: Equatable, Sendable {
    var canonicalId: String
    var recordClass: String
    var disposition: String
}

struct EvidenceReport: Equatable, Sendable {
    var accepted: Bool
    var stopReason: String?
    var schemaVersion: String
    var contractVersion: String
    var gate1CPass: Bool
    var prospectiveEvidence: String
    var studyStarted: Bool
    var syntheticIsPersonalEvidence: Bool
    var mayDisplayAsPersonalEvidence: Bool
    var personalUseAuthorized: Bool
    var phoneExport: String
    var scoredCells: Int
    var abstainedCells: Int
    var absoluteErrorSum: Int
    var missingOutcomes: Int
    var partialOutcomes: Int
    var expiredForecasts: Int
    var duplicatesDeduped: Int
    var conflictsQuarantined: Int
    var quarantinedIds: [String]
    var maeByClass: [String: EvidenceClassScore]
    var dispositions: [EvidenceDisposition]

    func differences(from expected: [String: Any]) -> [String] {
        var found: [String] = []
        for key in expected.keys.sorted() {
            let actual = field(key)
            let wanted = expected[key] ?? NSNull()
            if !jsonEqual(actual, wanted) {
                found.append(key)
            }
        }
        return found
    }

    private func field(_ key: String) -> Any {
        switch key {
        case "accepted": return accepted
        case "stop_reason": return stopReason ?? NSNull()
        case "gate_1c_pass": return gate1CPass
        case "prospective_evidence": return prospectiveEvidence
        case "study_started": return studyStarted
        case "synthetic_is_personal_evidence": return syntheticIsPersonalEvidence
        case "may_display_as_personal_evidence": return mayDisplayAsPersonalEvidence
        case "personal_use_authorized": return personalUseAuthorized
        case "phone_export": return phoneExport
        case "scored_cells": return scoredCells
        case "abstained_cells": return abstainedCells
        case "absolute_error_sum": return absoluteErrorSum
        case "missing_outcomes": return missingOutcomes
        case "partial_outcomes": return partialOutcomes
        case "expired_forecasts": return expiredForecasts
        case "duplicates_deduped": return duplicatesDeduped
        case "conflicts_quarantined": return conflictsQuarantined
        case "quarantined_ids": return quarantinedIds.map { $0 as Any }
        case "mae_by_class":
            var rendered: [String: Any] = [:]
            for (label, score) in maeByClass {
                rendered[label] = [
                    "scored_cells": score.scoredCells as Any,
                    "absolute_error_sum": score.absoluteErrorSum as Any,
                ]
            }
            return rendered
        case "dispositions":
            var rows: [Any] = []
            for row in dispositions {
                let item: [String: Any] = [
                    "canonical_id": row.canonicalId,
                    "record_class": row.recordClass,
                    "disposition": row.disposition,
                ]
                rows.append(item)
            }
            return rows
        default:
            return NSNull()
        }
    }
}

private enum JSONCell {
    case missing
    case value(Int)
    case bad
}

private func reject(_ reason: String) -> EvidenceReport {
    EvidenceReport(
        accepted: false,
        stopReason: reason,
        schemaVersion: EvidenceContract.schemaVersion,
        contractVersion: EvidenceContract.contractVersion,
        gate1CPass: false,
        prospectiveEvidence: EvidenceContract.pending,
        studyStarted: false,
        syntheticIsPersonalEvidence: false,
        mayDisplayAsPersonalEvidence: false,
        personalUseAuthorized: false,
        phoneExport: "NOT_PERFORMED",
        scoredCells: 0,
        abstainedCells: 0,
        absoluteErrorSum: 0,
        missingOutcomes: 0,
        partialOutcomes: 0,
        expiredForecasts: 0,
        duplicatesDeduped: 0,
        conflictsQuarantined: 0,
        quarantinedIds: [],
        maeByClass: [:],
        dispositions: []
    )
}

private func accept() -> EvidenceReport {
    var report = reject("unused")
    report.accepted = true
    report.stopReason = nil
    return report
}

private func sha256(_ text: String) -> String {
    SHA256Digest.hex(Data(text.utf8))
}

private func jsonObject(_ value: Any) -> [String: Any]? {
    if let object = value as? [String: Any] {
        return object
    }
    guard let object = value as? NSDictionary else { return nil }
    var rendered: [String: Any] = [:]
    for (key, item) in object {
        guard let key = key as? String else { return nil }
        rendered[key] = item
    }
    return rendered
}

private func jsonArray(_ value: Any) -> [Any]? {
    if let list = value as? [Any] {
        return list
    }
    if let list = value as? [String] {
        return list.map { $0 as Any }
    }
    if let list = value as? NSArray {
        return list.map { $0 }
    }
    return nil
}

private func jsonBool(_ value: Any) -> Bool? {
    // JSON booleans are encoded as "c". Integers, including 0 and 1, are not.
    guard let number = value as? NSNumber else { return nil }
    if String(cString: number.objCType) == "c" {
        return number.boolValue
    }
    return nil
}

private func wholeNumber(_ value: Any) -> Int? {
    if jsonBool(value) != nil || value is NSNull {
        return nil
    }
    if let number = value as? NSNumber {
        let double = number.doubleValue
        let int = number.intValue
        if double != Double(int) {
            return nil
        }
        return int
    }
    if let int = value as? Int {
        return int
    }
    return nil
}

private func jsonCell(_ value: Any) -> JSONCell {
    if value is NSNull {
        return .missing
    }
    guard let number = wholeNumber(value), (1...900).contains(number) else {
        return .bad
    }
    return .value(number)
}

private func cellText(_ value: Any) -> String {
    switch jsonCell(value) {
    case .missing:
        return "missing"
    case let .value(number):
        return String(number)
    case .bad:
        if let number = wholeNumber(value) {
            return String(number)
        }
        return "bad"
    }
}

private func cellList(_ value: Any) -> String {
    (jsonArray(value) ?? []).map(cellText).joined(separator: ",")
}

private func epochScalar(_ value: Any) -> String {
    if let text = value as? String {
        return text
    }
    if let number = wholeNumber(value) {
        return String(number)
    }
    return ""
}

private func clock(_ value: Any) -> String? {
    guard let text = value as? String, UTCTimestamp.validate(text) else { return nil }
    return text
}

private func isAfter(_ lhs: String, _ rhs: String) -> Bool {
    UTCTimestamp.compare(lhs, rhs) == .orderedDescending
}

private func isBefore(_ lhs: String, _ rhs: String) -> Bool {
    UTCTimestamp.compare(lhs, rhs) == .orderedAscending
}

private func structuralProblem(_ archive: [String: Any]) -> String? {
    if archive["schema_version"] as? String != EvidenceContract.schemaVersion {
        return "malformed"
    }
    if archive["contract_version"] as? String != EvidenceContract.contractVersion {
        return "malformed"
    }
    if archive["units"] as? String != "mg/dL" {
        return "malformed"
    }
    return nil
}

private func authorizationProblem(_ archive: [String: Any]) -> String? {
    guard let started = jsonBool(archive["study_started"] ?? NSNull()) else {
        return "malformed"
    }
    if started {
        return "study_not_authorized"
    }
    guard let phone = jsonBool(archive["collect_from_phone"] ?? NSNull()) else {
        return "malformed"
    }
    if phone {
        return "phone_collection_refused"
    }
    guard let observer = jsonBool(archive["live_observer_connected"] ?? NSNull()) else {
        return "malformed"
    }
    if observer {
        return "live_observer_connected"
    }
    guard let phi = jsonBool(archive["contains_phi"] ?? NSNull()),
          let synthetic = jsonBool(archive["synthetic"] ?? NSNull()),
          let personal = jsonBool(archive["not_personal_health_data"] ?? NSNull())
    else {
        return "malformed"
    }
    if phi || (synthetic && personal == false) {
        return "privacy"
    }
    if synthetic == false {
        return "personal_evidence_refused"
    }
    guard let consent = archive["research_consent"] as? String else {
        return "malformed"
    }
    if consent == "withdrawn" {
        return "consent_withdrawn"
    }
    if consent != EvidenceContract.requiredConsent {
        return "consent_not_granted"
    }
    if archive["generation_delay_policy"] as? String != EvidenceContract.generationDelayPolicy {
        return "prospective_mechanics"
    }
    return nil
}

private func exportProblem(_ value: Any) -> String? {
    guard let epoch = jsonObject(value) else { return "malformed" }
    if wholeNumber(epoch["context_steps"] ?? NSNull()) == EvidenceContract.rejectedContext {
        return "export_contract"
    }
    let expected: [String: Any] = [
        "architecture": EvidenceContract.architecture,
        "channels": EvidenceContract.channels,
        "context_steps": EvidenceContract.contextSteps,
        "horizon_steps": EvidenceContract.horizonSteps,
        "observation_masks": EvidenceContract.observationMasks,
        "packed_width": EvidenceContract.packedWidth,
        "parameters": EvidenceContract.parameters,
        "step_minutes": EvidenceContract.stepMinutes,
        "weights": EvidenceContract.weights,
    ]
    for (key, wanted) in expected {
        let actual = epoch[key] ?? NSNull()
        if let text = wanted as? String {
            if actual as? String != text {
                return "export_contract"
            }
        } else if wholeNumber(actual) != wholeNumber(wanted) {
            return "export_contract"
        }
    }
    guard let epochID = epoch["epoch_id"] as? String, !epochID.isEmpty else {
        return "malformed"
    }
    return nil
}

private func horizonMinutes(_ archive: [String: Any]) -> (problem: String?, minutes: [Int]) {
    guard let raw = jsonArray(archive["horizon_minutes"] ?? NSNull()), !raw.isEmpty else {
        return ("inconsistent_horizons", [])
    }
    var minutes: [Int] = []
    for item in raw {
        guard let number = wholeNumber(item), number > 0 else {
            return ("inconsistent_horizons", [])
        }
        minutes.append(number)
    }
    if minutes != minutes.sorted() || Set(minutes).count != minutes.count {
        return ("inconsistent_horizons", [])
    }
    return (nil, minutes)
}

private func limitProblem(
    _ archive: [String: Any],
    count: Int,
    archiveBytes: Int
) -> String? {
    guard let maxRecords = wholeNumber(archive["max_records"] ?? NSNull()), maxRecords > 0 else {
        return "malformed"
    }
    guard let maxBytes = wholeNumber(archive["max_archive_bytes"] ?? NSNull()), maxBytes > 0,
          archiveBytes >= 0
    else {
        return "malformed"
    }
    if count > maxRecords || archiveBytes > maxBytes {
        return "resource_limit"
    }
    return nil
}

private func lengthProblem(_ record: [String: Any], width: Int) -> Bool {
    let keys = [
        "target_utc",
        "outcome_mg_dl",
        "point_mg_dl",
        "q05_mg_dl",
        "q95_mg_dl",
        "abstain",
    ]
    for key in keys {
        guard let values = jsonArray(record[key] ?? NSNull()), values.count == width else {
            return true
        }
    }
    return false
}

private func identityProblem(_ record: [String: Any], epochSHA: String) -> String? {
    guard let artifact = record["artifact_sha256"] as? String,
          let forecast = record["forecast_sha256"] as? String
    else {
        return "malformed"
    }
    if artifact != epochSHA {
        return "artifact_identity_mismatch"
    }
    if forecast != EvidenceContract.forecastSHA256(record) {
        return "artifact_identity_mismatch"
    }
    return nil
}

private func timestampProblem(
    _ record: [String: Any],
    horizon: [Int]
) -> (reason: String?, origin: String?, generated: String?, lastTarget: String?) {
    guard let origin = clock(record["origin_utc"] ?? NSNull()),
          let generated = clock(record["forecast_generated_utc"] ?? NSNull()),
          let cutoff = clock(record["input_cutoff_utc"] ?? NSNull()),
          let recording = clock(record["recording_utc"] ?? NSNull())
    else {
        return ("bad_time_order", nil, nil, nil)
    }
    if isAfter(cutoff, origin) || isAfter(cutoff, generated) || isBefore(generated, origin) {
        return ("bad_time_order", nil, nil, nil)
    }
    if isBefore(recording, generated) {
        return ("bad_time_order", nil, nil, nil)
    }
    guard let targets = jsonArray(record["target_utc"] ?? NSNull()), targets.count == horizon.count else {
        return ("bad_time_order", nil, nil, nil)
    }
    var last = ""
    for (offset, raw) in zip(horizon, targets) {
        guard let expected = UTCTimestamp.addMinutes(origin, minutes: offset),
              let parsed = clock(raw),
              parsed == expected
        else {
            return ("bad_time_order", nil, nil, nil)
        }
        last = parsed
    }
    return (nil, origin, generated, last)
}

private func outcomeProblem(
    _ record: [String: Any],
    generated: String,
    lastTarget: String,
    horizon: [Int]
) -> String? {
    guard let status = record["outcome_status"] as? String else { return "malformed" }
    if status != "mature" && status != "missing" && status != "partial" {
        return "malformed"
    }
    guard let rawCells = jsonArray(record["outcome_mg_dl"] ?? NSNull()) else {
        return "malformed"
    }
    var cells: [Int?] = []
    for value in rawCells {
        switch jsonCell(value) {
        case .bad:
            return "malformed"
        case .missing:
            cells.append(nil)
        case let .value(number):
            cells.append(number)
        }
    }
    let availableRaw = record["outcome_available_utc"] ?? NSNull()
    let available = availableRaw is NSNull ? nil : clock(availableRaw)
    if !(availableRaw is NSNull), available == nil {
        return "bad_time_order"
    }
    guard let origin = clock(record["origin_utc"] ?? NSNull()) else {
        return "bad_time_order"
    }
    let targetTimes = horizon.compactMap { UTCTimestamp.addMinutes(origin, minutes: $0) }
    if targetTimes.count != horizon.count {
        return "bad_time_order"
    }
    if status == "missing" {
        if cells.contains(where: { $0 != nil }) || available != nil {
            return "bad_time_order"
        }
        return nil
    }
    if status == "mature" {
        if cells.contains(where: { $0 == nil }) || available == nil {
            return "bad_time_order"
        }
        if let available, isBefore(available, lastTarget) {
            return "bad_time_order"
        }
        return nil
    }
    let present = cells.enumerated().compactMap { index, cell in cell == nil ? nil : index }
    let missing = cells.enumerated().compactMap { index, cell in cell == nil ? index : nil }
    if present.isEmpty || missing.isEmpty {
        return "bad_time_order"
    }
    if present != Array(0..<present[present.count - 1] + 1) {
        return "bad_time_order"
    }
    guard let available else { return "bad_time_order" }
    let lastPresent = targetTimes[present[present.count - 1]]
    let firstMissing = targetTimes[missing[0]]
    if isBefore(available, lastPresent) || !isBefore(available, firstMissing) {
        return "bad_time_order"
    }
    if !isAfter(available, generated) {
        return "bad_time_order"
    }
    return nil
}

private func intervalProblem(_ record: [String: Any]) -> String? {
    guard let points = jsonArray(record["point_mg_dl"] ?? NSNull()),
          let lows = jsonArray(record["q05_mg_dl"] ?? NSNull()),
          let highs = jsonArray(record["q95_mg_dl"] ?? NSNull()),
          let flags = jsonArray(record["abstain"] ?? NSNull())
    else {
        return "malformed"
    }
    for index in flags.indices {
        guard let abstain = jsonBool(flags[index]) else { return "malformed" }
        let point = jsonCell(points[index])
        let low = jsonCell(lows[index])
        let high = jsonCell(highs[index])
        guard case let .value(pointValue) = point else { return "corrupted_intervals" }
        if case .bad = low { return "corrupted_intervals" }
        if case .bad = high { return "corrupted_intervals" }
        let lowValue = bound(low)
        let highValue = bound(high)
        if abstain {
            if (lowValue == nil) != (highValue == nil) {
                return "corrupted_intervals"
            }
            if lowValue == nil {
                continue
            }
        } else if lowValue == nil || highValue == nil {
            return "corrupted_intervals"
        }
        guard let lowValue, let highValue else { return "corrupted_intervals" }
        if lowValue > pointValue || pointValue > highValue || lowValue > highValue {
            return "corrupted_intervals"
        }
    }
    return nil
}

private func bound(_ cell: JSONCell) -> Int? {
    if case let .value(number) = cell {
        return number
    }
    return nil
}

private func inferClass(
    freeze: String,
    lastInspected: String,
    origin: String,
    generated: String,
    outcomeAvailable: String?
) -> String {
    if !isAfter(origin, lastInspected) {
        return "previously_inspected_historical_replay"
    }
    if isBefore(generated, freeze) {
        return "post_freeze_replay"
    }
    if let outcomeAvailable, !isAfter(outcomeAvailable, generated) {
        return "post_freeze_replay"
    }
    return "genuine_prospective"
}

private func recordProblem(
    _ value: Any,
    horizon: [Int],
    epochSHA: String,
    freeze: String,
    lastInspected: String
) -> String? {
    guard let record = jsonObject(value) else { return "malformed" }
    guard let canonical = record["canonical_id"] as? String, !canonical.isEmpty else {
        return "malformed"
    }
    guard let availability = record["availability"] as? String,
          availability == "available" || availability == "expired"
    else {
        return "malformed"
    }
    if lengthProblem(record, width: horizon.count) {
        return "inconsistent_horizons"
    }
    if let reason = identityProblem(record, epochSHA: epochSHA) {
        return reason
    }
    let times = timestampProblem(record, horizon: horizon)
    if let reason = times.reason {
        return reason
    }
    guard let generated = times.generated, let lastTarget = times.lastTarget else {
        return "bad_time_order"
    }
    if let reason = outcomeProblem(
        record,
        generated: generated,
        lastTarget: lastTarget,
        horizon: horizon
    ) {
        return reason
    }
    guard let stated = record["record_class"] as? String,
          EvidenceContract.classOrder.contains(stated)
    else {
        return "malformed"
    }
    let availableRaw = record["outcome_available_utc"] ?? NSNull()
    let available = availableRaw is NSNull ? nil : clock(availableRaw)
    guard let origin = times.origin else { return "bad_time_order" }
    let inferred = inferClass(
        freeze: freeze,
        lastInspected: lastInspected,
        origin: origin,
        generated: generated,
        outcomeAvailable: available
    )
    if stated != inferred {
        return "prospective_mechanics"
    }
    return intervalProblem(record)
}

private func outcomeIdentity(_ record: [String: Any]) -> String {
    let availableRaw = record["outcome_available_utc"] ?? NSNull()
    let availableText = availableRaw is NSNull ? "missing" : (availableRaw as? String ?? "missing")
    let cells = cellList(record["outcome_mg_dl"] ?? NSNull())
    let forecast = record["forecast_sha256"] as? String ?? ""
    let status = record["outcome_status"] as? String ?? ""
    return [
        "outcome_status=\(status)",
        "outcome_available=\(availableText)",
        "outcome=\(cells)",
        "forecast=\(forecast)",
        "",
    ].joined(separator: "\n")
}

private func applyScores(_ report: inout EvidenceReport, records: [Any]) {
    let objects = records.compactMap(jsonObject)
    var dispositions = Array(repeating: "", count: objects.count)
    var groups: [String: [Int]] = [:]
    var order: [String] = []
    for (index, record) in objects.enumerated() {
        let canonical = record["canonical_id"] as? String ?? ""
        if groups[canonical] == nil {
            order.append(canonical)
        }
        groups[canonical, default: []].append(index)
    }
    var quarantined = Set<String>()
    var duplicates = 0
    var conflicts = 0
    for canonical in order {
        let indexes = groups[canonical] ?? []
        let payloads = Set(indexes.map { outcomeIdentity(objects[$0]) })
        if payloads.count == 1 {
            duplicates += max(0, indexes.count - 1)
            for index in indexes.dropFirst() {
                dispositions[index] = "deduped"
            }
            continue
        }
        conflicts += indexes.count
        quarantined.insert(canonical)
        for index in indexes {
            dispositions[index] = "quarantined"
        }
    }
    var classScores: [String: EvidenceClassScore] = [:]
    for index in objects.indices {
        if dispositions[index] == "deduped" || dispositions[index] == "quarantined" {
            continue
        }
        let record = objects[index]
        let status = record["outcome_status"] as? String ?? ""
        if status == "missing" {
            report.missingOutcomes += 1
        } else if status == "partial" {
            report.partialOutcomes += 1
        }
        if record["availability"] as? String == "expired" {
            report.expiredForecasts += 1
        }
        let generated = clock(record["forecast_generated_utc"] ?? NSNull())
        let availableRaw = record["outcome_available_utc"] ?? NSNull()
        let matured = availableRaw is NSNull ? nil : clock(availableRaw)
        let matureAfter = generated != nil
            && matured != nil
            && isAfter(matured ?? "", generated ?? "")
            && record["availability"] as? String == "available"
            && status != "missing"
        let flags = jsonArray(record["abstain"] ?? NSNull()) ?? []
        let outcomes = jsonArray(record["outcome_mg_dl"] ?? NSNull()) ?? []
        let points = jsonArray(record["point_mg_dl"] ?? NSNull()) ?? []
        var rowScored = 0
        var rowAbstain = 0
        var rowError = 0
        for step in flags.indices {
            if jsonBool(flags[step]) == true {
                rowAbstain += 1
                report.abstainedCells += 1
                continue
            }
            if !matureAfter || step >= outcomes.count || step >= points.count {
                continue
            }
            guard case let .value(outcome) = jsonCell(outcomes[step]),
                  case let .value(point) = jsonCell(points[step])
            else {
                continue
            }
            rowError += abs(point - outcome)
            rowScored += 1
        }
        report.scoredCells += rowScored
        report.absoluteErrorSum += rowError
        if rowScored > 0 {
            dispositions[index] = "scored"
            let label = record["record_class"] as? String ?? ""
            var bucket = classScores[label] ?? EvidenceClassScore(scoredCells: 0, absoluteErrorSum: 0)
            bucket.scoredCells += rowScored
            bucket.absoluteErrorSum += rowError
            classScores[label] = bucket
        } else if rowAbstain == flags.count && matureAfter {
            dispositions[index] = "abstained"
        } else {
            dispositions[index] = "retained"
        }
    }
    var mae: [String: EvidenceClassScore] = [:]
    for label in EvidenceContract.classOrder {
        if let score = classScores[label], score.scoredCells > 0 {
            mae[label] = score
        }
    }
    report.duplicatesDeduped = duplicates
    report.conflictsQuarantined = conflicts
    report.quarantinedIds = quarantined.sorted()
    report.maeByClass = mae
    report.dispositions = objects.indices.map { index in
        EvidenceDisposition(
            canonicalId: objects[index]["canonical_id"] as? String ?? "",
            recordClass: objects[index]["record_class"] as? String ?? "",
            disposition: dispositions[index]
        )
    }
}

private func jsonEqual(_ lhs: Any, _ rhs: Any) -> Bool {
    if lhs is NSNull && rhs is NSNull {
        return true
    }
    if let left = jsonBool(lhs), let right = jsonBool(rhs) {
        return left == right
    }
    if let left = lhs as? String, let right = rhs as? String {
        return left == right
    }
    if let left = wholeNumber(lhs), let right = wholeNumber(rhs) {
        return left == right
    }
    if let left = jsonArray(lhs), let right = jsonArray(rhs), left.count == right.count {
        return zip(left, right).allSatisfy { jsonEqual($0.0, $0.1) }
    }
    if let left = jsonObject(lhs), let right = jsonObject(rhs), left.count == right.count {
        return left.allSatisfy { key, value in
            guard let other = right[key] else { return false }
            return jsonEqual(value, other)
        }
    }
    return false
}
