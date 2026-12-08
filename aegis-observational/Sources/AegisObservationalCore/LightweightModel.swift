import Foundation

public enum LightweightModelLimits {
    public static let maxTrees = 64
    public static let maxDepth = 8
    public static let maxNodesPerTree = 256
    public static let maxFeatures = 128
}

public enum LightweightModelError: Error, Equatable, Sendable {
    case malformed(String)
    case unsupportedFamily(String)
    case bounds(String)
    case hashMismatch
    case featureCountMismatch(Int, Int)
}

public struct PreprocessingSpec: Codable, Equatable, Sendable {
    public var impute: [String: Double]
    public var scale: [String: Double]
    public var center: [String: Double]

    public init(
        impute: [String: Double] = [:],
        scale: [String: Double] = [:],
        center: [String: Double] = [:]
    ) {
        self.impute = impute
        self.scale = scale
        self.center = center
    }
}

public struct RidgeSpec: Codable, Equatable, Sendable {
    public var intercept: Double
    public var coefficients: [Double]

    public init(intercept: Double, coefficients: [Double]) {
        self.intercept = intercept
        self.coefficients = coefficients
    }
}

public struct LightweightNode: Codable, Equatable, Sendable {
    public var featureIndex: Int?
    public var threshold: Double?
    public var left: Int?
    public var right: Int?
    public var defaultLeft: Bool?
    public var leafValue: Double?

    public init(
        featureIndex: Int? = nil,
        threshold: Double? = nil,
        left: Int? = nil,
        right: Int? = nil,
        defaultLeft: Bool? = nil,
        leafValue: Double? = nil
    ) {
        self.featureIndex = featureIndex
        self.threshold = threshold
        self.left = left
        self.right = right
        self.defaultLeft = defaultLeft
        self.leafValue = leafValue
    }

    public static func leaf(_ value: Double) -> LightweightNode {
        LightweightNode(leafValue: value)
    }

    public static func split(
        feature: Int,
        threshold: Double,
        left: Int,
        right: Int,
        defaultLeft: Bool
    ) -> LightweightNode {
        LightweightNode(
            featureIndex: feature,
            threshold: threshold,
            left: left,
            right: right,
            defaultLeft: defaultLeft,
            leafValue: nil
        )
    }
}

public struct LightweightTree: Codable, Equatable, Sendable {
    public var nodes: [LightweightNode]

    public init(nodes: [LightweightNode]) {
        self.nodes = nodes
    }
}

public struct QuantileHead: Codable, Equatable, Sendable {
    public var quantile: String
    public var offset: Double
    public var trees: [LightweightTree]

    public init(quantile: String, offset: Double, trees: [LightweightTree] = []) {
        self.quantile = quantile
        self.offset = offset
        self.trees = trees
    }
}

public struct CalibrationSpec: Codable, Equatable, Sendable {
    public var kind: String
    public var scale: Double
    public var bias: Double

    public init(kind: String = "identity", scale: Double = 1, bias: Double = 0) {
        self.kind = kind
        self.scale = scale
        self.bias = bias
    }

    public static let identity = CalibrationSpec()
}

public struct AbstentionSpec: Codable, Equatable, Sendable {
    public var maxMissingFraction: Double
    public var minimumMgDl: Double
    public var maximumMgDl: Double

    public init(maxMissingFraction: Double, minimumMgDl: Double, maximumMgDl: Double) {
        self.maxMissingFraction = maxMissingFraction
        self.minimumMgDl = minimumMgDl
        self.maximumMgDl = maximumMgDl
    }
}

public struct LightweightPrediction: Equatable, Sendable {
    public var pointMgDl: Double?
    public var quantiles: [String: Double]
    public var abstained: Bool
    public var abstentionReason: String?

    public init(
        pointMgDl: Double?,
        quantiles: [String: Double],
        abstained: Bool,
        abstentionReason: String?
    ) {
        self.pointMgDl = pointMgDl
        self.quantiles = quantiles
        self.abstained = abstained
        self.abstentionReason = abstentionReason
    }
}

/// Frozen `aegis.lightweight_model.v1` artifact.
///
/// Point formula, applied after preprocessing:
/// `ridge = intercept + dot(coefficients, x)`
/// `lightgbm = base_score + learning_rate * sum(tree leaves)`
/// `hybrid = ridge + lightgbm`
/// `point = calibration.scale * family + calibration.bias`
/// `quantile = point + offset + learning_rate * sum(head trees)`
///
/// A split sends `value <= threshold` left. A missing input (NaN or the
/// sentinel, and not imputed) follows `default_left` and is not compared to the threshold.
public struct LightweightModelArtifact: Codable, Equatable, Sendable {
    public var schemaVersion: String
    public var modelID: String
    public var modelFamily: String
    public var horizonMinutes: Int
    public var featureNames: [String]
    public var missingSentinel: Double
    public var preprocessing: PreprocessingSpec
    public var ridge: RidgeSpec?
    public var trees: [LightweightTree]
    public var baseScore: Double
    public var learningRate: Double
    public var quantileHeads: [QuantileHead]
    public var calibration: CalibrationSpec
    public var abstention: AbstentionSpec
    public var integritySHA256: String

    public init(
        schemaVersion: String = "aegis.lightweight_model.v1",
        modelID: String,
        modelFamily: String,
        horizonMinutes: Int,
        featureNames: [String],
        missingSentinel: Double,
        preprocessing: PreprocessingSpec = PreprocessingSpec(),
        ridge: RidgeSpec? = nil,
        trees: [LightweightTree] = [],
        baseScore: Double = 0,
        learningRate: Double = 1,
        quantileHeads: [QuantileHead] = [],
        calibration: CalibrationSpec = .identity,
        abstention: AbstentionSpec,
        integritySHA256: String = ""
    ) {
        self.schemaVersion = schemaVersion
        self.modelID = modelID
        self.modelFamily = modelFamily
        self.horizonMinutes = horizonMinutes
        self.featureNames = featureNames
        self.missingSentinel = missingSentinel
        self.preprocessing = preprocessing
        self.ridge = ridge
        self.trees = trees
        self.baseScore = baseScore
        self.learningRate = learningRate
        self.quantileHeads = quantileHeads
        self.calibration = calibration
        self.abstention = abstention
        self.integritySHA256 = integritySHA256
    }

    public func sealed() throws -> LightweightModelArtifact {
        try validateStructure()
        var copy = self
        copy.integritySHA256 = ""
        let bytes = try CanonicalJSON.encode(copy)
        copy.integritySHA256 = SHA256Digest.hex(bytes)
        return copy
    }

    public func predict(_ features: [Double]) throws -> LightweightPrediction {
        try validateStructure()
        guard features.count == featureNames.count else {
            throw LightweightModelError.featureCountMismatch(features.count, featureNames.count)
        }
        let prepared = preprocess(features)
        if prepared.missingFraction > abstention.maxMissingFraction {
            return abstain("missing_fraction")
        }
        let familyPoint: Double
        switch modelFamily {
        case "ridge_ar":
            guard let ridge else { return abstain("ridge_missing") }
            if prepared.missing.contains(where: { $0 }) {
                return abstain("feature_missing")
            }
            familyPoint = ridgePoint(ridge, prepared.values)
        case "lightgbm_direct":
            familyPoint = try lightGBMPoint(prepared.values, prepared.missing)
        case "lightgbm_hybrid_ridge":
            guard let ridge else { return abstain("ridge_missing") }
            if prepared.missing.contains(where: { $0 }) {
                return abstain("feature_missing")
            }
            familyPoint = ridgePoint(ridge, prepared.values) + (try lightGBMPoint(prepared.values, prepared.missing))
        default:
            throw LightweightModelError.unsupportedFamily(modelFamily)
        }
        let point = calibration.scale * familyPoint + calibration.bias
        guard point.isFinite,
              point >= abstention.minimumMgDl,
              point <= abstention.maximumMgDl
        else {
            return abstain("outside_range")
        }
        var quantiles: [String: Double] = [:]
        for head in quantileHeads {
            var extra = 0.0
            for tree in head.trees {
                extra += try walk(tree, features: prepared.values, missing: prepared.missing)
            }
            let value = point + head.offset + learningRate * extra
            guard value.isFinite else { return abstain("non_finite_quantile") }
            quantiles[head.quantile] = value
        }
        return LightweightPrediction(
            pointMgDl: point,
            quantiles: quantiles,
            abstained: false,
            abstentionReason: nil
        )
    }

    public func validateIntegrity() throws {
        try validateStructure()
        var copy = self
        let claimed = integritySHA256
        copy.integritySHA256 = ""
        let bytes = try CanonicalJSON.encode(copy)
        guard SHA256Digest.hex(bytes) == claimed, !claimed.isEmpty else {
            throw LightweightModelError.hashMismatch
        }
    }

    func validateStructure() throws {
        guard schemaVersion == "aegis.lightweight_model.v1" else {
            throw LightweightModelError.malformed("schema")
        }
        guard modelID.isEmpty == false else { throw LightweightModelError.malformed("model_id") }
        guard horizonMinutes > 0 else { throw LightweightModelError.malformed("horizon") }
        guard featureNames.isEmpty == false, featureNames.count <= LightweightModelLimits.maxFeatures else {
            throw LightweightModelError.bounds("features")
        }
        guard Set(featureNames).count == featureNames.count else {
            throw LightweightModelError.malformed("duplicate_feature")
        }
        guard missingSentinel.isFinite, baseScore.isFinite, learningRate.isFinite else {
            throw LightweightModelError.malformed("non_finite_scalar")
        }
        let names = Set(featureNames)
        for key in preprocessing.impute.keys where names.contains(key) == false {
            throw LightweightModelError.malformed("unknown_impute_feature")
        }
        for key in preprocessing.scale.keys where names.contains(key) == false {
            throw LightweightModelError.malformed("unknown_scale_feature")
        }
        for key in preprocessing.center.keys where names.contains(key) == false {
            throw LightweightModelError.malformed("unknown_center_feature")
        }
        for value in preprocessing.impute.values where value.isFinite == false {
            throw LightweightModelError.malformed("non_finite_impute")
        }
        for value in preprocessing.scale.values where value.isFinite == false {
            throw LightweightModelError.malformed("non_finite_scale")
        }
        for value in preprocessing.center.values where value.isFinite == false {
            throw LightweightModelError.malformed("non_finite_center")
        }
        switch modelFamily {
        case "ridge_ar":
            guard let ridge, trees.isEmpty else { throw LightweightModelError.malformed("ridge_shape") }
            guard ridge.coefficients.count == featureNames.count, ridge.intercept.isFinite else {
                throw LightweightModelError.malformed("ridge_coefficients")
            }
            guard ridge.coefficients.allSatisfy(\.isFinite) else {
                throw LightweightModelError.malformed("ridge_coefficients")
            }
        case "lightgbm_direct":
            guard ridge == nil, trees.isEmpty == false else {
                throw LightweightModelError.malformed("lightgbm_shape")
            }
        case "lightgbm_hybrid_ridge":
            guard let ridge, trees.isEmpty == false else {
                throw LightweightModelError.malformed("hybrid_shape")
            }
            guard ridge.coefficients.count == featureNames.count, ridge.intercept.isFinite else {
                throw LightweightModelError.malformed("ridge_coefficients")
            }
            guard ridge.coefficients.allSatisfy(\.isFinite) else {
                throw LightweightModelError.malformed("ridge_coefficients")
            }
        default:
            throw LightweightModelError.unsupportedFamily(modelFamily)
        }
        let headTrees = quantileHeads.reduce(0) { $0 + $1.trees.count }
        if trees.count + headTrees > LightweightModelLimits.maxTrees {
            throw LightweightModelError.bounds("tree_count")
        }
        for tree in trees {
            try validate(tree)
        }
        guard abstention.maxMissingFraction.isFinite,
              abstention.maxMissingFraction >= 0,
              abstention.maxMissingFraction <= 1,
              abstention.minimumMgDl.isFinite,
              abstention.maximumMgDl.isFinite,
              abstention.minimumMgDl < abstention.maximumMgDl
        else {
            throw LightweightModelError.malformed("abstention")
        }
        switch calibration.kind {
        case "identity":
            guard calibration.scale == 1, calibration.bias == 0 else {
                throw LightweightModelError.malformed("identity_calibration")
            }
        case "linear":
            guard calibration.scale.isFinite, calibration.bias.isFinite else {
                throw LightweightModelError.malformed("calibration")
            }
        default:
            throw LightweightModelError.malformed("calibration_kind")
        }
        var seenQuantiles: Set<String> = []
        for head in quantileHeads {
            guard seenQuantiles.insert(head.quantile).inserted else {
                throw LightweightModelError.malformed("duplicate_quantile")
            }
            guard let numeric = Double(head.quantile), numeric > 0, numeric < 1, head.offset.isFinite else {
                throw LightweightModelError.malformed("quantile_head")
            }
            for tree in head.trees {
                try validate(tree)
            }
        }
    }

    private func validate(_ tree: LightweightTree) throws {
        guard tree.nodes.isEmpty == false, tree.nodes.count <= LightweightModelLimits.maxNodesPerTree else {
            throw LightweightModelError.bounds("node_count")
        }
        var seen = [Bool](repeating: false, count: tree.nodes.count)
        try walkStructure(tree, index: 0, depth: 0, seen: &seen)
        if seen.contains(false) {
            throw LightweightModelError.malformed("unreachable_node")
        }
    }

    private func walkStructure(
        _ tree: LightweightTree,
        index: Int,
        depth: Int,
        seen: inout [Bool]
    ) throws {
        guard index >= 0, index < tree.nodes.count, seen[index] == false else {
            throw LightweightModelError.malformed("tree_cycle_or_index")
        }
        if depth > LightweightModelLimits.maxDepth {
            throw LightweightModelError.bounds("depth")
        }
        seen[index] = true
        let node = tree.nodes[index]
        if let leaf = node.leafValue {
            guard leaf.isFinite,
                  node.threshold == nil,
                  node.left == nil,
                  node.right == nil,
                  node.featureIndex == nil,
                  node.defaultLeft == nil
            else {
                throw LightweightModelError.malformed("leaf_shape")
            }
            return
        }
        guard let feature = node.featureIndex,
              let threshold = node.threshold,
              let left = node.left,
              let right = node.right,
              let _ = node.defaultLeft
        else {
            throw LightweightModelError.malformed("split_shape")
        }
        guard threshold.isFinite else { throw LightweightModelError.malformed("nan_threshold") }
        guard feature >= 0, feature < featureNames.count else {
            throw LightweightModelError.bounds("feature_index")
        }
        try walkStructure(tree, index: left, depth: depth + 1, seen: &seen)
        try walkStructure(tree, index: right, depth: depth + 1, seen: &seen)
    }

    private struct PreparedFeatures {
        var values: [Double]
        var missing: [Bool]
        var missingFraction: Double
    }

    private func preprocess(_ raw: [Double]) -> PreparedFeatures {
        var values = raw
        var missing = [Bool](repeating: false, count: raw.count)
        for index in raw.indices {
            let name = featureNames[index]
            let isMissing = raw[index].isNaN || raw[index] == missingSentinel
            if isMissing, let imputed = preprocessing.impute[name] {
                values[index] = imputed
                missing[index] = false
            } else if isMissing {
                values[index] = missingSentinel
                missing[index] = true
            } else {
                let center = preprocessing.center[name] ?? 0
                let scale = preprocessing.scale[name] ?? 1
                values[index] = (raw[index] - center) * scale
                missing[index] = false
            }
        }
        let missingCount = missing.filter { $0 }.count
        let fraction = Double(missingCount) / Double(raw.count)
        return PreparedFeatures(values: values, missing: missing, missingFraction: fraction)
    }

    private func ridgePoint(_ ridge: RidgeSpec, _ values: [Double]) -> Double {
        var total = ridge.intercept
        for index in values.indices {
            total += ridge.coefficients[index] * values[index]
        }
        return total
    }

    private func lightGBMPoint(_ values: [Double], _ missing: [Bool]) throws -> Double {
        var total = baseScore
        for tree in trees {
            total += learningRate * (try walk(tree, features: values, missing: missing))
        }
        return total
    }

    private func walk(_ tree: LightweightTree, features: [Double], missing: [Bool]) throws -> Double {
        var index = 0
        var depth = 0
        while true {
            if depth > LightweightModelLimits.maxDepth {
                throw LightweightModelError.bounds("depth")
            }
            let node = tree.nodes[index]
            if let leaf = node.leafValue {
                return leaf
            }
            guard let feature = node.featureIndex,
                  let threshold = node.threshold,
                  let left = node.left,
                  let right = node.right,
                  let defaultLeft = node.defaultLeft
            else {
                throw LightweightModelError.malformed("split_shape")
            }
            let goLeft: Bool
            if missing[feature] || features[feature].isNaN || features[feature] == missingSentinel {
                goLeft = defaultLeft
            } else if features[feature] <= threshold {
                goLeft = true
            } else {
                goLeft = false
            }
            index = goLeft ? left : right
            depth += 1
        }
    }

    private func abstain(_ reason: String) -> LightweightPrediction {
        LightweightPrediction(pointMgDl: nil, quantiles: [:], abstained: true, abstentionReason: reason)
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case modelID = "model_id"
        case modelFamily = "model_family"
        case horizonMinutes = "horizon_minutes"
        case featureNames = "feature_names"
        case missingSentinel = "missing_sentinel"
        case preprocessing
        case ridge
        case trees
        case baseScore = "base_score"
        case learningRate = "learning_rate"
        case quantileHeads = "quantile_heads"
        case calibration
        case abstention
        case integritySHA256 = "integrity_sha256"
    }
}

public struct LightweightResearchModel: ResearchModel, Sendable {
    public let artifact: LightweightModelArtifact
    public let provenance: ModelProvenance

    public init(artifact: LightweightModelArtifact) throws {
        try artifact.validateIntegrity()
        self.artifact = artifact
        self.provenance = try ModelProvenance(
            modelID: artifact.modelID,
            modelVersion: artifact.schemaVersion,
            artifactHash: .known(artifact.integritySHA256)
        )
    }

    public init(artifactData: Data) throws {
        let decoded: LightweightModelArtifact
        do {
            decoded = try JSONDecoder().decode(LightweightModelArtifact.self, from: artifactData)
        } catch let error as LightweightModelError {
            throw error
        } catch {
            throw LightweightModelError.malformed("undecodable")
        }
        try self.init(artifact: decoded)
    }

    public func predict(_ features: [Double]) throws -> LightweightPrediction {
        try artifact.predict(features)
    }

    public func evaluate(record: ObservationalResearchRecord) -> RetrospectiveEvaluation {
        var reasons: [String] = []
        guard case .known(let samples) = record.cgmHistory else {
            reasons.append("features_unavailable")
            return finish(record: record, reasons: reasons, comparisons: [])
        }
        let known = samples.compactMap { sample -> (Int64, Int)? in
            guard case .known(let time) = sample.timestampUTC,
                  case .known(let glucose) = sample.glucoseMgdl
            else { return nil }
            return (time, glucose)
        }
        var features: [Double] = []
        for name in artifact.featureNames {
            guard let lag = Self.lagIndex(name) else {
                reasons.append("features_unavailable")
                return finish(record: record, reasons: reasons, comparisons: [])
            }
            if lag < known.count {
                features.append(Double(known[known.count - 1 - lag].1))
            } else {
                features.append(artifact.missingSentinel)
            }
        }
        let prediction: LightweightPrediction
        do {
            prediction = try artifact.predict(features)
        } catch {
            reasons.append("model_rejected_features")
            return finish(record: record, reasons: reasons, comparisons: [])
        }
        guard prediction.abstained == false, let point = prediction.pointMgDl else {
            reasons.append(prediction.abstentionReason ?? "abstained")
            return finish(record: record, reasons: reasons, comparisons: [])
        }
        guard point.isFinite, point == Double(Int(point)) else {
            reasons.append("non_integer_point")
            return finish(record: record, reasons: reasons, comparisons: [])
        }
        let predicted = Int(point)
        guard let anchor = known.last?.0 else {
            reasons.append("features_unavailable")
            return finish(record: record, reasons: reasons, comparisons: [])
        }
        let target = anchor + Int64(artifact.horizonMinutes) * 60
        guard let observed = known.first(where: { $0.0 == target }) else {
            reasons.append("outcome_not_in_record")
            return RetrospectiveEvaluation(
                recordID: record.recordID,
                modelID: artifact.modelID,
                abstained: true,
                abstentionReasons: reasons,
                horizonComparisons: [
                    HorizonComparison(
                        seriesKind: "aegis",
                        horizonMinutes: artifact.horizonMinutes,
                        predictedMgdl: .known(predicted),
                        observedMgdl: .unknown,
                        absoluteErrorMgdl: .unknown,
                        outcome: "abstained"
                    ),
                ]
            )
        }
        let error = abs(predicted - observed.1)
        return RetrospectiveEvaluation(
            recordID: record.recordID,
            modelID: artifact.modelID,
            abstained: false,
            abstentionReasons: reasons,
            horizonComparisons: [
                HorizonComparison(
                    seriesKind: "aegis",
                    horizonMinutes: artifact.horizonMinutes,
                    predictedMgdl: .known(predicted),
                    observedMgdl: .known(observed.1),
                    absoluteErrorMgdl: .known(error),
                    outcome: "compared"
                ),
            ]
        )
    }

    private func finish(
        record: ObservationalResearchRecord,
        reasons: [String],
        comparisons: [HorizonComparison]
    ) -> RetrospectiveEvaluation {
        RetrospectiveEvaluation(
            recordID: record.recordID,
            modelID: artifact.modelID,
            abstained: true,
            abstentionReasons: reasons,
            horizonComparisons: comparisons
        )
    }

    private static func lagIndex(_ name: String) -> Int? {
        let prefix = "cgm_lag_"
        guard name.hasPrefix(prefix), let value = Int(name.dropFirst(prefix.count)), value >= 0 else {
            return nil
        }
        return value
    }
}
