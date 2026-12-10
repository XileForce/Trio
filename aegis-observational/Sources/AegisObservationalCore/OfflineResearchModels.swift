import Foundation

public struct SyntheticNumericBooster: Codable, Sendable {
    struct Node: Codable, Sendable {
        let id: Int
        let value: Double?
        let feature: Int?
        let threshold: Double?
        let missing: String?
        let defaultLeft: Bool?
        let left: Int?
        let right: Int?
    }
    public let objective: String
    public let names: [String]
    let trees: [[Node]]

    public func compile(identity: String) throws -> CompiledLightweightModel {
        try Self.compile(identity: identity, names: names, horizon: 5, point: booster())
    }

    func booster() throws -> TreeBooster {
        guard ["regression", "quantile"].contains(objective), !trees.isEmpty else {
            throw LightweightModelError.malformed("unsupported_representation")
        }
        return TreeBooster(trees: try trees.map { tree in
            LightweightTree(nodes: try tree.map { n in
                if let value = n.value {
                    guard n.feature == nil, n.threshold == nil, n.missing == nil,
                          n.defaultLeft == nil, n.left == nil, n.right == nil else {
                        throw LightweightModelError.malformed("leaf_shape")
                    }
                    return .leaf(value, nodeID: n.id)
                }
                guard let feature = n.feature, let threshold = n.threshold, let missing = n.missing,
                      ["NaN", "None"].contains(missing), let direction = n.defaultLeft,
                      let left = n.left, let right = n.right, left != right else {
                    throw LightweightModelError.malformed("unsupported_representation")
                }
                return .split(nodeID: n.id, feature: feature, threshold: threshold, left: left, right: right,
                              defaultLeft: direction, missingType: missing)
            })
        })
    }

    static func compile(identity: String, names: [String], horizon: Int, point: TreeBooster,
                        low: TreeBooster? = nil, high: TreeBooster? = nil) throws -> CompiledLightweightModel {
        let artifact = legacyArtifact(identity: identity, names: names, horizon: horizon, point: point, low: low, high: high)
        return try CompiledLightweightModel(artifact: artifact.sealed())
    }

    static func legacyArtifact(identity: String, names: [String], horizon: Int, point: TreeBooster,
                               low: TreeBooster? = nil, high: TreeBooster? = nil) -> LightweightModelArtifact {
        LightweightModelArtifact(modelID: identity, modelFamily: "lightgbm_direct",
            horizonMinutes: horizon, featureNames: names,
            preprocessing: PreprocessingSpec(imputerMedians: Array(repeating: 0, count: names.count)),
            abstention: AbstentionSpec(minFiniteFeatures: 0, maxMissingFraction: 1, minCgmMgDl: 0, maxCgmMgDl: 500),
            trees: point, quantileHeads: ["0.05": QuantileHead(trees: low ?? point), "0.95": QuantileHead(trees: high ?? point)])
    }
}

public struct SyntheticShortHorizon: Decodable, Sendable {
    struct Gate: Decodable, Sendable {
        let maxAge: Double
        let minimum: Double
        let maximum: Double
        let maxZ: Double
        let maxWidth: Double
        let indices: [Int]
        let medians: [Double]
        let scales: [Double]
    }
    public enum Lineage: String, Sendable {
        case phase13 = "frozen_phase1_3"
        case phase15 = "phase15_epoch"
    }
    public struct Dependencies: Decodable, Sendable {
        let artifactIdentity: String
        let requiresInsulin: Bool
    }
    public struct Result: Sendable {
        public let reason: String
        public let values: [Double]?
    }
    public struct Model: Sendable {
        public let identity: String
        public let dependencyIdentity: Lineage
        public let horizon: Int
        let names: [String]
        let heads: CompiledLightweightModel
        let gate: Gate
        let padding: Double

        public func predict(names supplied: [String], row: [Double?]) -> Result {
            predict(names: supplied, row: row, width: gate.maxWidth)
        }

        func predict(names supplied: [String], row: [Double?], width: Double) -> Result {
            func reject(_ reason: String) -> Result { Result(reason: reason, values: nil) }
            guard supplied == names, row.count == names.count else { return reject("ABSTAIN_SCHEMA_MISMATCH") }
            func slot(_ name: String) -> Double? { names.firstIndex(of: name).flatMap { row[$0] } }
            guard row.compactMap({ $0 }).allSatisfy(\.isFinite) else { return reject("NONFINITE_INPUT") }
            guard let bg = slot("bg_now"), let age = slot("cgm_age_sec"), age <= gate.maxAge else {
                return reject("ABSTAIN_STALE_OR_MISSING_CGM")
            }
            if slot("is_post_gap_warmup") == 1 { return reject("ABSTAIN_POST_GAP_WARMUP") }
            if bg < gate.minimum || bg > gate.maximum || abs(slot("bg_roc_15m") ?? 0) > 10 ||
                gate.indices.indices.contains(where: { j in row[gate.indices[j]].map {
                    abs($0 - gate.medians[j]) / gate.scales[j] > gate.maxZ
                } ?? false }) { return reject("ABSTAIN_OOD_INPUT") }
            let features = row.map { $0.map { Double(Float($0)) } }
            guard features.compactMap({ $0 }).allSatisfy(\.isFinite) else { return reject("NONFINITE_INPUT") }
            guard let (point, low, high) = try? heads.rawResearchHeads(features) else { return reject("INVALID_ARTIFACT") }
            let lower = min(point, low) - padding
            let upper = max(point, high) + padding
            guard [point, low, high, lower, upper, upper-lower].allSatisfy(\.isFinite) else { return reject("NONFINITE_OUTPUT") }
            guard lower <= point, point <= upper else { return reject("INVALID_UNCERTAINTY_BOUNDS") }
            if upper-lower > width { return reject("ABSTAIN_INTERVAL_TOO_WIDE") }
            return Result(reason: "OK", values: [point, lower, upper])
        }
    }

    public let horizon: Int
    let identity: String
    let units: String
    let heads: [String: SyntheticNumericBooster]
    let padding: Double
    let alpha: Double
    let gate: Gate
    let expected: [[Double]]
    let reasons: [String]

    public func compile(schema: ResearchFeatureSchema, lineage: Lineage, dependencies: Dependencies) throws -> Model {
        guard dependencies.artifactIdentity == identity, !dependencies.requiresInsulin else {
            throw LightweightModelError.malformed("short_horizon_dependencies")
        }
        guard [30,60].contains(horizon), units == "mg/dL", schema.names.count == 44,
              ["bg_now", "bg_roc_15m", "cgm_age_sec", "is_post_gap_warmup"].allSatisfy(schema.names.contains),
              let pt = heads["pt"], let lo = heads["lo"], let hi = heads["hi"], heads.count == 3,
              pt.objective == "regression", lo.objective == "quantile", hi.objective == "quantile",
              [pt, lo, hi].allSatisfy({ $0.names == schema.names }),
              [padding, alpha, gate.maxAge, gate.minimum, gate.maximum, gate.maxZ, gate.maxWidth].allSatisfy(\.isFinite),
              gate.maxAge >= 0, gate.maxZ >= 0, gate.maxWidth >= 0, gate.maximum > gate.minimum,
              alpha > 0, alpha < 1, gate.indices.allSatisfy(schema.names.indices.contains),
              gate.indices.count == gate.scales.count, gate.indices.count == gate.medians.count,
              gate.medians.allSatisfy(\.isFinite), gate.scales.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw LightweightModelError.malformed("short_horizon_metadata")
        }
        return Model(identity: identity + "_" + lineage.rawValue, dependencyIdentity: lineage, horizon: horizon, names: schema.names,
            heads: try SyntheticNumericBooster.compile(identity: identity, names: schema.names, horizon: horizon,
                point: pt.booster(), low: lo.booster(), high: hi.booster()), gate: gate, padding: padding)
    }

    public static func predict(model: Model?, names: [String], row: [Double?]) -> Result {
        model?.predict(names: names, row: row) ?? Result(reason: "MISSING_ARTIFACT", values: nil)
    }
}
