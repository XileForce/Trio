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

/// Medians and optional z-score parameters, aligned with `feature_names`.
/// Ridge uses both. Direct LightGBM stores medians and does not apply them.
public struct PreprocessingSpec: Equatable, Sendable {
    public var imputerMedians: [Double]
    public var scalerMeans: [Double]?
    public var scalerStds: [Double]?

    public init(
        imputerMedians: [Double],
        scalerMeans: [Double]? = nil,
        scalerStds: [Double]? = nil
    ) {
        self.imputerMedians = imputerMedians
        self.scalerMeans = scalerMeans
        self.scalerStds = scalerStds
    }
}

public struct RidgeSpec: Equatable, Sendable {
    public var intercept: Double
    public var coefficients: [Double]

    public init(intercept: Double, coefficients: [Double]) {
        self.intercept = intercept
        self.coefficients = coefficients
    }
}

public struct LightweightNode: Equatable, Sendable {
    public var nodeID: Int
    public var isLeaf: Bool
    public var featureIndex: Int?
    public var threshold: Double?
    public var defaultLeft: Bool?
    public var missingType: String?
    public var decisionType: String?
    public var leftChild: Int?
    public var rightChild: Int?
    public var leafValue: Double?

    public init(
        nodeID: Int,
        isLeaf: Bool,
        featureIndex: Int? = nil,
        threshold: Double? = nil,
        defaultLeft: Bool? = nil,
        missingType: String? = nil,
        decisionType: String? = nil,
        leftChild: Int? = nil,
        rightChild: Int? = nil,
        leafValue: Double? = nil
    ) {
        self.nodeID = nodeID
        self.isLeaf = isLeaf
        self.featureIndex = featureIndex
        self.threshold = threshold
        self.defaultLeft = defaultLeft
        self.missingType = missingType
        self.decisionType = decisionType
        self.leftChild = leftChild
        self.rightChild = rightChild
        self.leafValue = leafValue
    }

    public static func leaf(_ value: Double, nodeID: Int) -> LightweightNode {
        LightweightNode(nodeID: nodeID, isLeaf: true, leafValue: value)
    }

    public static func split(
        nodeID: Int,
        feature: Int,
        threshold: Double,
        left: Int,
        right: Int,
        defaultLeft: Bool,
        missingType: String = "NaN"
    ) -> LightweightNode {
        LightweightNode(
            nodeID: nodeID,
            isLeaf: false,
            featureIndex: feature,
            threshold: threshold,
            defaultLeft: defaultLeft,
            missingType: missingType,
            decisionType: "<=",
            leftChild: left,
            rightChild: right
        )
    }
}

public struct LightweightTree: Equatable, Sendable {
    public var nodes: [LightweightNode]

    public init(nodes: [LightweightNode]) {
        self.nodes = nodes
    }
}

/// One LightGBM booster. `learning_rate` is the export multiplier (1 in the
/// golden artifacts). `training_learning_rate` is recorded and not applied.
/// Dumped `leaf_value` is already the contribution.
public struct TreeBooster: Equatable, Sendable {
    public var baseScore: Double
    public var learningRate: Double
    public var trainingLearningRate: Double
    public var shrinkageFoldedIntoLeaves: Bool
    public var trees: [LightweightTree]

    public init(
        baseScore: Double = 0,
        learningRate: Double = 1,
        trainingLearningRate: Double = 1,
        shrinkageFoldedIntoLeaves: Bool = true,
        trees: [LightweightTree]
    ) {
        self.baseScore = baseScore
        self.learningRate = learningRate
        self.trainingLearningRate = trainingLearningRate
        self.shrinkageFoldedIntoLeaves = shrinkageFoldedIntoLeaves
        self.trees = trees
    }
}

public struct QuantileHead: Equatable, Sendable {
    public var trees: TreeBooster

    public init(trees: TreeBooster) {
        self.trees = trees
    }
}

public struct CalibrationSpec: Equatable, Sendable {
    public var method: String
    public var qHat: Double?
    public var lowerOffset: Double
    public var upperOffset: Double

    public init(method: String, qHat: Double? = nil, lowerOffset: Double = 0, upperOffset: Double = 0) {
        self.method = method
        self.qHat = qHat
        self.lowerOffset = lowerOffset
        self.upperOffset = upperOffset
    }

    public static let none = CalibrationSpec(method: "none")
}

public struct AbstentionSpec: Equatable, Sendable {
    public var minFiniteFeatures: Int
    public var maxMissingFraction: Double
    public var minCgmMgDl: Double
    public var maxCgmMgDl: Double

    public init(
        minFiniteFeatures: Int,
        maxMissingFraction: Double,
        minCgmMgDl: Double,
        maxCgmMgDl: Double
    ) {
        self.minFiniteFeatures = minFiniteFeatures
        self.maxMissingFraction = maxMissingFraction
        self.minCgmMgDl = minCgmMgDl
        self.maxCgmMgDl = maxCgmMgDl
    }
}

public struct LightweightPrediction: Equatable, Sendable {
    public var pointMgDl: Double?
    public var quantiles: [String: Double]
    public var abstained: Bool
    public var abstentionReason: String?

    public var q05: Double? { quantiles["0.05"] }
    public var q95: Double? { quantiles["0.95"] }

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

/// Frozen `aegis.lightweight_model.v1` artifact, decoded from the Python export.
///
/// `ridge_ar`: impute medians, then `(x - mean) / std` (a std of 0 is 1), then
/// `intercept + dot`. `fixed_offset` replaces the interval with
/// `point + lower_offset` and `point + upper_offset`.
///
/// `lightgbm_direct`: point trees see the raw row. Medians are not applied.
/// Quantile heads are summed, crossed with `min`/`max` against the point, then calibrated.
///
/// `lightgbm_hybrid_ridge`: ridge uses the scaled row. Residual trees use the raw row.
/// Residual heads are crossed against the residual point, then the ridge point is added.
///
/// Tree output is `base_score + learning_rate * sum(leaf_value)`.
/// A split sends `value <= threshold` left. Missing values follow LightGBM 4.7
/// `missing_type`: `NaN` uses `default_left`, `None` substitutes 0 then compares,
/// `Zero` substitutes 0 for NaN and treats `abs(value) <= 1e-35` as `default_left`.
public struct LightweightModelArtifact: Equatable, Sendable {
    public var schemaVersion: String
    public var modelID: String
    public var modelFamily: String
    public var horizonMinutes: Int
    public var featureNames: [String]
    public var missingSentinel: Double?
    public var preprocessing: PreprocessingSpec
    public var calibration: CalibrationSpec
    public var abstention: AbstentionSpec
    public var ridge: RidgeSpec?
    public var trees: TreeBooster?
    public var quantileHeads: [String: QuantileHead]
    public var integritySHA256: String

    public init(
        schemaVersion: String = "aegis.lightweight_model.v1",
        modelID: String,
        modelFamily: String,
        horizonMinutes: Int,
        featureNames: [String],
        missingSentinel: Double? = nil,
        preprocessing: PreprocessingSpec,
        calibration: CalibrationSpec = .none,
        abstention: AbstentionSpec,
        ridge: RidgeSpec? = nil,
        trees: TreeBooster? = nil,
        quantileHeads: [String: QuantileHead] = [:],
        integritySHA256: String = ""
    ) {
        self.schemaVersion = schemaVersion
        self.modelID = modelID
        self.modelFamily = modelFamily
        self.horizonMinutes = horizonMinutes
        self.featureNames = featureNames
        self.missingSentinel = missingSentinel
        self.preprocessing = preprocessing
        self.calibration = calibration
        self.abstention = abstention
        self.ridge = ridge
        self.trees = trees
        self.quantileHeads = quantileHeads
        self.integritySHA256 = integritySHA256
    }

    public func sealed() throws -> LightweightModelArtifact {
        try validateStructure()
        var copy = self
        copy.integritySHA256 = ""
        let body = try copy.canonicalBody()
        copy.integritySHA256 = SHA256Digest.hex(Data(body.utf8))
        return copy
    }

    public func canonicalBody() throws -> String {
        try PythonCanonicalJSON.render(canonicalPairs())
    }

    public func canonicalData() throws -> Data {
        var pairs = try canonicalPairs()
        pairs.append(("integrity_sha256", .string(integritySHA256)))
        return Data(try PythonCanonicalJSON.render(pairs).utf8)
    }

    public func predict(_ features: [Double]) throws -> LightweightPrediction {
        try predict(features.map { value -> Double? in
            if value.isNaN { return nil }
            if let missingSentinel, value == missingSentinel { return nil }
            return value
        })
    }

    public func predict(_ features: [Double?]) throws -> LightweightPrediction {
        try validateIntegrity()
        guard features.count == featureNames.count else {
            throw LightweightModelError.featureCountMismatch(features.count, featureNames.count)
        }
        if let reason = abstain(features) {
            return abstained(reason)
        }
        switch modelFamily {
        case "ridge_ar":
            let point = try ridgePoint(features)
            let calibrated = try applyCalibration(point: point, q05: point, q95: point)
            return publish(calibrated)
        case "lightgbm_direct":
            let point = try boosterScore(try requireTrees(), features)
            let raw05 = try boosterScore(try requireHead("0.05"), features)
            let raw95 = try boosterScore(try requireHead("0.95"), features)
            let crossed = try applyCalibration(
                point: point,
                q05: min(raw05, point),
                q95: max(raw95, point)
            )
            return publish(crossed)
        case "lightgbm_hybrid_ridge":
            let statistical = try ridgePoint(features)
            let residual = try boosterScore(try requireTrees(), features)
            let raw05 = try boosterScore(try requireHead("0.05"), features)
            let raw95 = try boosterScore(try requireHead("0.95"), features)
            let crossed05 = min(raw05, residual)
            let crossed95 = max(raw95, residual)
            let calibrated = try applyCalibration(
                point: statistical + residual,
                q05: statistical + crossed05,
                q95: statistical + crossed95
            )
            return publish(calibrated)
        default:
            throw LightweightModelError.unsupportedFamily(modelFamily)
        }
    }

    /// Leaf reached by one point-booster tree. Branch probes use this.
    public func pointTreeLeaf(treeIndex: Int, features: [Double?]) throws -> Double {
        try validateIntegrity()
        guard features.count == featureNames.count else {
            throw LightweightModelError.featureCountMismatch(features.count, featureNames.count)
        }
        let booster = try requireTrees()
        guard booster.trees.indices.contains(treeIndex) else {
            throw LightweightModelError.bounds("tree_index")
        }
        return try walk(booster.trees[treeIndex], features: features)
    }

    public func validateIntegrity() throws {
        try validateStructure()
        let body = try canonicalBody()
        guard integritySHA256.isEmpty == false, SHA256Digest.hex(Data(body.utf8)) == integritySHA256 else {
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
        if let missingSentinel {
            guard missingSentinel.isFinite else { throw LightweightModelError.malformed("non_finite_scalar") }
        }
        guard preprocessing.imputerMedians.count == featureNames.count else {
            throw LightweightModelError.malformed("imputer_medians")
        }
        guard preprocessing.imputerMedians.allSatisfy(\.isFinite) else {
            throw LightweightModelError.malformed("non_finite_impute")
        }
        switch (preprocessing.scalerMeans, preprocessing.scalerStds) {
        case (nil, nil):
            break
        case let (means?, stds?):
            guard means.count == featureNames.count, stds.count == featureNames.count else {
                throw LightweightModelError.malformed("scaler")
            }
            guard means.allSatisfy(\.isFinite), stds.allSatisfy(\.isFinite) else {
                throw LightweightModelError.malformed("non_finite_scaler")
            }
        default:
            throw LightweightModelError.malformed("scaler")
        }
        try validateCalibration()
        try validateAbstention()
        switch modelFamily {
        case "ridge_ar":
            guard let ridge, trees == nil, quantileHeads.isEmpty else {
                throw LightweightModelError.malformed("ridge_shape")
            }
            try validateRidge(ridge)
        case "lightgbm_direct":
            guard ridge == nil, let trees, trees.trees.isEmpty == false else {
                throw LightweightModelError.malformed("lightgbm_shape")
            }
            guard quantileHeads.keys.sorted() == ["0.05", "0.95"] else {
                throw LightweightModelError.malformed("quantile_head")
            }
        case "lightgbm_hybrid_ridge":
            guard let ridge, let trees, trees.trees.isEmpty == false else {
                throw LightweightModelError.malformed("hybrid_shape")
            }
            try validateRidge(ridge)
            guard quantileHeads.keys.sorted() == ["0.05", "0.95"] else {
                throw LightweightModelError.malformed("quantile_head")
            }
        default:
            throw LightweightModelError.unsupportedFamily(modelFamily)
        }
        var treeCount = trees?.trees.count ?? 0
        if let trees {
            try validate(trees)
        }
        for head in quantileHeads.values {
            treeCount += head.trees.trees.count
            try validate(head.trees)
        }
        if treeCount > LightweightModelLimits.maxTrees {
            throw LightweightModelError.bounds("tree_count")
        }
    }

    private func validateRidge(_ ridge: RidgeSpec) throws {
        guard ridge.coefficients.count == featureNames.count, ridge.intercept.isFinite else {
            throw LightweightModelError.malformed("ridge_coefficients")
        }
        guard ridge.coefficients.allSatisfy(\.isFinite) else {
            throw LightweightModelError.malformed("ridge_coefficients")
        }
    }

    private func validateCalibration() throws {
        guard calibration.lowerOffset.isFinite, calibration.upperOffset.isFinite else {
            throw LightweightModelError.malformed("calibration")
        }
        switch calibration.method {
        case "none", "fixed_offset", "additive":
            if let qHat = calibration.qHat {
                guard qHat.isFinite else { throw LightweightModelError.malformed("calibration") }
            }
        case "split_conformal":
            guard let qHat = calibration.qHat, qHat.isFinite else {
                throw LightweightModelError.malformed("calibration")
            }
        default:
            throw LightweightModelError.malformed("calibration_method")
        }
    }

    private func validateAbstention() throws {
        guard abstention.minFiniteFeatures >= 0,
              abstention.maxMissingFraction.isFinite,
              abstention.maxMissingFraction >= 0,
              abstention.maxMissingFraction <= 1,
              abstention.minCgmMgDl.isFinite,
              abstention.maxCgmMgDl.isFinite,
              abstention.minCgmMgDl < abstention.maxCgmMgDl
        else {
            throw LightweightModelError.malformed("abstention")
        }
    }

    private func validate(_ booster: TreeBooster) throws {
        guard booster.baseScore.isFinite, booster.learningRate.isFinite, booster.trainingLearningRate.isFinite else {
            throw LightweightModelError.malformed("non_finite_scalar")
        }
        guard booster.shrinkageFoldedIntoLeaves else {
            throw LightweightModelError.malformed("shrinkage_not_folded")
        }
        for tree in booster.trees {
            try validate(tree)
        }
    }

    private func validate(_ tree: LightweightTree) throws {
        guard tree.nodes.isEmpty == false, tree.nodes.count <= LightweightModelLimits.maxNodesPerTree else {
            throw LightweightModelError.bounds("node_count")
        }
        var byID: [Int: LightweightNode] = [:]
        for node in tree.nodes {
            guard byID.updateValue(node, forKey: node.nodeID) == nil else {
                throw LightweightModelError.malformed("duplicate_node")
            }
        }
        guard byID[0] != nil else { throw LightweightModelError.malformed("root") }
        var seen: Set<Int> = []
        try walkStructure(0, depth: 0, byID: byID, seen: &seen, stack: [])
        if seen.count != byID.count {
            throw LightweightModelError.malformed("unreachable_node")
        }
    }

    private func walkStructure(
        _ nodeID: Int,
        depth: Int,
        byID: [Int: LightweightNode],
        seen: inout Set<Int>,
        stack: [Int]
    ) throws {
        if depth > LightweightModelLimits.maxDepth {
            throw LightweightModelError.bounds("depth")
        }
        if stack.contains(nodeID) {
            throw LightweightModelError.malformed("tree_cycle_or_index")
        }
        guard let node = byID[nodeID] else {
            throw LightweightModelError.malformed("tree_cycle_or_index")
        }
        seen.insert(nodeID)
        if node.isLeaf {
            guard let leaf = node.leafValue, leaf.isFinite,
                  node.threshold == nil,
                  node.leftChild == nil,
                  node.rightChild == nil,
                  node.featureIndex == nil,
                  node.defaultLeft == nil,
                  node.missingType == nil,
                  node.decisionType == nil
            else {
                throw LightweightModelError.malformed("leaf_shape")
            }
            return
        }
        guard node.decisionType == "<=" else {
            throw LightweightModelError.malformed("decision_type")
        }
        guard let missingType = node.missingType, ["NaN", "None", "Zero"].contains(missingType) else {
            throw LightweightModelError.malformed("missing_type")
        }
        guard let feature = node.featureIndex,
              let threshold = node.threshold,
              let left = node.leftChild,
              let right = node.rightChild,
              node.defaultLeft != nil
        else {
            throw LightweightModelError.malformed("split_shape")
        }
        guard threshold.isFinite else { throw LightweightModelError.malformed("nan_threshold") }
        guard feature >= 0, feature < featureNames.count else {
            throw LightweightModelError.bounds("feature_index")
        }
        var next = stack
        next.append(nodeID)
        try walkStructure(left, depth: depth + 1, byID: byID, seen: &seen, stack: next)
        try walkStructure(right, depth: depth + 1, byID: byID, seen: &seen, stack: next)
    }

    private func abstain(_ features: [Double?]) -> String? {
        let finite = features.reduce(0) { $0 + (isMissing($1) ? 0 : 1) }
        let missing = features.count - finite
        if finite < abstention.minFiniteFeatures {
            return "min_finite_features"
        }
        if Double(missing) / Double(features.count) > abstention.maxMissingFraction {
            return "missing_fraction"
        }
        let cgmIndex = featureNames.firstIndex(of: "bg_now") ?? 0
        let cgm = features[cgmIndex]
        if isMissing(cgm) == false, let cgm {
            if cgm < abstention.minCgmMgDl || cgm > abstention.maxCgmMgDl {
                return "outside_range"
            }
        }
        return nil
    }

    private func ridgePoint(_ features: [Double?]) throws -> Double {
        guard let ridge else { throw LightweightModelError.malformed("ridge_missing") }
        var total = ridge.intercept
        for index in features.indices {
            var value = isMissing(features[index]) ? preprocessing.imputerMedians[index] : features[index]!
            if let means = preprocessing.scalerMeans, let stds = preprocessing.scalerStds {
                var std = stds[index]
                if std == 0 { std = 1 }
                value = (value - means[index]) / std
            }
            total += ridge.coefficients[index] * value
        }
        return total
    }

    private func requireTrees() throws -> TreeBooster {
        guard let trees else { throw LightweightModelError.malformed("trees_missing") }
        return trees
    }

    private func requireHead(_ key: String) throws -> TreeBooster {
        guard let head = quantileHeads[key] else {
            throw LightweightModelError.malformed("quantile_head")
        }
        return head.trees
    }

    private func boosterScore(_ booster: TreeBooster, _ features: [Double?]) throws -> Double {
        var total = booster.baseScore
        for tree in booster.trees {
            total += booster.learningRate * (try walk(tree, features: features))
        }
        return total
    }

    private func walk(_ tree: LightweightTree, features: [Double?]) throws -> Double {
        var byID: [Int: LightweightNode] = [:]
        for node in tree.nodes {
            byID[node.nodeID] = node
        }
        var nodeID = 0
        var depth = 0
        var seen: Set<Int> = []
        while true {
            if depth > LightweightModelLimits.maxDepth {
                throw LightweightModelError.bounds("depth")
            }
            guard seen.insert(nodeID).inserted, let node = byID[nodeID] else {
                throw LightweightModelError.malformed("tree_cycle_or_index")
            }
            if node.isLeaf {
                guard let leaf = node.leafValue else {
                    throw LightweightModelError.malformed("leaf_shape")
                }
                return leaf
            }
            guard let feature = node.featureIndex,
                  let threshold = node.threshold,
                  let left = node.leftChild,
                  let right = node.rightChild,
                  let defaultLeft = node.defaultLeft,
                  let missingType = node.missingType
            else {
                throw LightweightModelError.malformed("split_shape")
            }
            let raw = feature < features.count ? features[feature] : nil
            let goLeft = try branchLeft(
                missingType: missingType,
                value: raw,
                threshold: threshold,
                defaultLeft: defaultLeft
            )
            nodeID = goLeft ? left : right
            depth += 1
        }
    }

    private func branchLeft(
        missingType: String,
        value: Double?,
        threshold: Double,
        defaultLeft: Bool
    ) throws -> Bool {
        let missing = isMissing(value)
        switch missingType {
        case "NaN":
            if missing { return defaultLeft }
            return value! <= threshold
        case "None":
            let substituted = missing ? 0 : value!
            return substituted <= threshold
        case "Zero":
            let substituted = missing ? 0 : value!
            if abs(substituted) <= 1e-35 { return defaultLeft }
            return substituted <= threshold
        default:
            throw LightweightModelError.malformed("missing_type")
        }
    }

    private func isMissing(_ value: Double?) -> Bool {
        guard let value else { return true }
        if value.isNaN { return true }
        if let missingSentinel, value == missingSentinel { return true }
        return false
    }

    private func applyCalibration(point: Double, q05: Double, q95: Double) throws -> (Double, Double, Double) {
        switch calibration.method {
        case "none":
            return (point, q05, q95)
        case "fixed_offset":
            return (point, point + calibration.lowerOffset, point + calibration.upperOffset)
        case "additive":
            return (point, q05 + calibration.lowerOffset, q95 + calibration.upperOffset)
        case "split_conformal":
            guard let qHat = calibration.qHat else {
                throw LightweightModelError.malformed("calibration")
            }
            return (point, point - qHat, point + qHat)
        default:
            throw LightweightModelError.malformed("calibration_method")
        }
    }

    private func publish(_ values: (Double, Double, Double)) -> LightweightPrediction {
        let (point, q05, q95) = values
        guard point.isFinite, q05.isFinite, q95.isFinite else {
            return abstained("non_finite")
        }
        return LightweightPrediction(
            pointMgDl: point,
            quantiles: ["0.05": q05, "0.95": q95],
            abstained: false,
            abstentionReason: nil
        )
    }

    private func abstained(_ reason: String) -> LightweightPrediction {
        LightweightPrediction(pointMgDl: nil, quantiles: [:], abstained: true, abstentionReason: reason)
    }

    private func canonicalPairs() throws -> [(String, PythonCanonicalJSON.Value)] {
        var pairs: [(String, PythonCanonicalJSON.Value)] = [
            ("abstention", try abstention.canonicalValue()),
            ("calibration", try calibration.canonicalValue()),
            ("feature_names", .array(featureNames.map { .string($0) })),
            ("horizon_minutes", .int(horizonMinutes)),
            ("missing_sentinel", try PythonCanonicalJSON.optionalDouble(missingSentinel)),
            ("model_family", .string(modelFamily)),
            ("model_id", .string(modelID)),
            ("preprocessing", try preprocessing.canonicalValue()),
            ("schema_version", .string(schemaVersion)),
        ]
        if quantileHeads.isEmpty == false {
            var heads: [(String, PythonCanonicalJSON.Value)] = []
            for key in quantileHeads.keys.sorted() {
                heads.append((key, try quantileHeads[key]!.canonicalValue()))
            }
            pairs.append(("quantile_heads", .object(heads)))
        }
        if let ridge {
            pairs.append(("ridge", try ridge.canonicalValue()))
        }
        if let trees {
            pairs.append(("trees", try trees.canonicalValue()))
        }
        return pairs
    }
}

extension PreprocessingSpec {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        var pairs: [(String, PythonCanonicalJSON.Value)] = [
            ("imputer_medians", try PythonCanonicalJSON.doubles(imputerMedians)),
        ]
        if let scalerMeans {
            pairs.append(("scaler_means", try PythonCanonicalJSON.doubles(scalerMeans)))
        }
        if let scalerStds {
            pairs.append(("scaler_stds", try PythonCanonicalJSON.doubles(scalerStds)))
        }
        return .object(pairs)
    }
}

extension RidgeSpec {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        .object([
            ("coefficients", try PythonCanonicalJSON.doubles(coefficients)),
            ("intercept", try PythonCanonicalJSON.finiteDouble(intercept)),
        ])
    }
}

extension CalibrationSpec {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        .object([
            ("lower_offset", try PythonCanonicalJSON.finiteDouble(lowerOffset)),
            ("method", .string(method)),
            ("q_hat", try PythonCanonicalJSON.optionalDouble(qHat)),
            ("upper_offset", try PythonCanonicalJSON.finiteDouble(upperOffset)),
        ])
    }
}

extension AbstentionSpec {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        .object([
            ("max_cgm_mg_dl", try PythonCanonicalJSON.finiteDouble(maxCgmMgDl)),
            ("max_missing_fraction", try PythonCanonicalJSON.finiteDouble(maxMissingFraction)),
            ("min_cgm_mg_dl", try PythonCanonicalJSON.finiteDouble(minCgmMgDl)),
            ("min_finite_features", .int(minFiniteFeatures)),
        ])
    }
}

extension QuantileHead {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        .object([("trees", try trees.canonicalValue())])
    }
}

extension TreeBooster {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        .object([
            ("base_score", try PythonCanonicalJSON.finiteDouble(baseScore)),
            ("learning_rate", try PythonCanonicalJSON.finiteDouble(learningRate)),
            ("shrinkage_folded_into_leaves", .bool(shrinkageFoldedIntoLeaves)),
            ("training_learning_rate", try PythonCanonicalJSON.finiteDouble(trainingLearningRate)),
            ("trees", .array(try trees.map { try $0.canonicalValue() })),
        ])
    }
}

extension LightweightTree {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        .object([("nodes", .array(try nodes.map { try $0.canonicalValue() }))])
    }
}

extension LightweightNode {
    func canonicalValue() throws -> PythonCanonicalJSON.Value {
        if isLeaf {
            guard let leafValue else { throw LightweightModelError.malformed("leaf_shape") }
            return .object([
                ("is_leaf", .bool(true)),
                ("leaf_value", try PythonCanonicalJSON.finiteDouble(leafValue)),
                ("node_id", .int(nodeID)),
            ])
        }
        guard let decisionType, let defaultLeft, let featureIndex, let leftChild, let missingType, let rightChild, let threshold else {
            throw LightweightModelError.malformed("split_shape")
        }
        return .object([
            ("decision_type", .string(decisionType)),
            ("default_left", .bool(defaultLeft)),
            ("feature_index", .int(featureIndex)),
            ("is_leaf", .bool(false)),
            ("left_child", .int(leftChild)),
            ("missing_type", .string(missingType)),
            ("node_id", .int(nodeID)),
            ("right_child", .int(rightChild)),
            ("threshold", try PythonCanonicalJSON.finiteDouble(threshold)),
        ])
    }
}

enum PythonCanonicalJSON {
    enum Value {
        case null
        case bool(Bool)
        case int(Int)
        case double(Double)
        case string(String)
        case array([Value])
        case object([(String, Value)])
    }

    static func render(_ pairs: [(String, Value)]) throws -> String {
        try render(.object(pairs))
    }

    static func renderFoundation(_ value: Any) throws -> String {
        if value is NSNull {
            return "null"
        }
        if let number = value as? NSNumber {
            let type = String(cString: number.objCType)
            if type == "c" || type == "B" {
                return number.boolValue ? "true" : "false"
            }
            if type == "d" || type == "f" {
                guard number.doubleValue.isFinite else {
                    throw LightweightModelError.malformed("non_finite")
                }
                return String(number.doubleValue)
            }
            return String(number.int64Value)
        }
        if let text = value as? String {
            return escape(text)
        }
        if let array = value as? [Any] {
            return "[" + (try array.map { try renderFoundation($0) }.joined(separator: ",")) + "]"
        }
        if let dictionary = value as? [String: Any] {
            let body = try dictionary.keys.sorted().map { key in
                escape(key) + ":" + (try renderFoundation(dictionary[key] as Any))
            }.joined(separator: ",")
            return "{" + body + "}"
        }
        throw LightweightModelError.malformed("canonical")
    }

    static func finiteDouble(_ value: Double) throws -> Value {
        guard value.isFinite else { throw LightweightModelError.malformed("non_finite") }
        return .double(value)
    }

    static func optionalDouble(_ value: Double?) throws -> Value {
        guard let value else { return .null }
        return try finiteDouble(value)
    }

    static func doubles(_ values: [Double]) throws -> Value {
        .array(try values.map { try finiteDouble($0) })
    }

    private static func render(_ value: Value) throws -> String {
        switch value {
        case .null:
            return "null"
        case .bool(let flag):
            return flag ? "true" : "false"
        case .int(let number):
            return String(number)
        case .double(let number):
            guard number.isFinite else { throw LightweightModelError.malformed("non_finite") }
            return String(number)
        case .string(let text):
            return escape(text)
        case .array(let items):
            return "[" + (try items.map { try render($0) }.joined(separator: ",")) + "]"
        case .object(let pairs):
            let sorted = pairs.sorted { $0.0 < $1.0 }
            let body = try sorted.map { escape($0.0) + ":" + (try render($0.1)) }.joined(separator: ",")
            return "{" + body + "}"
        }
    }

    private static func escape(_ text: String) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\\":
                out += "\\\\"
            case "\"":
                out += "\\\""
            case "\n":
                out += "\\n"
            case "\r":
                out += "\\r"
            case "\t":
                out += "\\t"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out += "\""
        return out
    }
}

extension LightweightModelArtifact: Decodable {
    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case modelID = "model_id"
        case modelFamily = "model_family"
        case horizonMinutes = "horizon_minutes"
        case featureNames = "feature_names"
        case missingSentinel = "missing_sentinel"
        case preprocessing
        case calibration
        case abstention
        case ridge
        case trees
        case quantileHeads = "quantile_heads"
        case integritySHA256 = "integrity_sha256"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try container.decode(String.self, forKey: .schemaVersion)
        modelID = try container.decode(String.self, forKey: .modelID)
        modelFamily = try container.decode(String.self, forKey: .modelFamily)
        horizonMinutes = try container.decode(Int.self, forKey: .horizonMinutes)
        featureNames = try container.decode([String].self, forKey: .featureNames)
        missingSentinel = try container.decodeIfPresent(Double.self, forKey: .missingSentinel)
        preprocessing = try container.decode(PreprocessingSpec.self, forKey: .preprocessing)
        calibration = try container.decode(CalibrationSpec.self, forKey: .calibration)
        abstention = try container.decode(AbstentionSpec.self, forKey: .abstention)
        ridge = try container.decodeIfPresent(RidgeSpec.self, forKey: .ridge)
        trees = try container.decodeIfPresent(TreeBooster.self, forKey: .trees)
        quantileHeads = try container.decodeIfPresent([String: QuantileHead].self, forKey: .quantileHeads) ?? [:]
        integritySHA256 = try container.decodeIfPresent(String.self, forKey: .integritySHA256) ?? ""
    }
}

extension PreprocessingSpec: Decodable {
    private enum CodingKeys: String, CodingKey {
        case imputerMedians = "imputer_medians"
        case scalerMeans = "scaler_means"
        case scalerStds = "scaler_stds"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        imputerMedians = try container.decode([Double].self, forKey: .imputerMedians)
        scalerMeans = try container.decodeIfPresent([Double].self, forKey: .scalerMeans)
        scalerStds = try container.decodeIfPresent([Double].self, forKey: .scalerStds)
    }
}

extension RidgeSpec: Decodable {
    private enum CodingKeys: String, CodingKey {
        case intercept
        case coefficients
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        intercept = try container.decode(Double.self, forKey: .intercept)
        coefficients = try container.decode([Double].self, forKey: .coefficients)
    }
}

extension CalibrationSpec: Decodable {
    private enum CodingKeys: String, CodingKey {
        case method
        case qHat = "q_hat"
        case lowerOffset = "lower_offset"
        case upperOffset = "upper_offset"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        method = try container.decode(String.self, forKey: .method)
        qHat = try container.decodeIfPresent(Double.self, forKey: .qHat)
        lowerOffset = try container.decode(Double.self, forKey: .lowerOffset)
        upperOffset = try container.decode(Double.self, forKey: .upperOffset)
    }
}

extension AbstentionSpec: Decodable {
    private enum CodingKeys: String, CodingKey {
        case minFiniteFeatures = "min_finite_features"
        case maxMissingFraction = "max_missing_fraction"
        case minCgmMgDl = "min_cgm_mg_dl"
        case maxCgmMgDl = "max_cgm_mg_dl"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        minFiniteFeatures = try container.decode(Int.self, forKey: .minFiniteFeatures)
        maxMissingFraction = try container.decode(Double.self, forKey: .maxMissingFraction)
        minCgmMgDl = try container.decode(Double.self, forKey: .minCgmMgDl)
        maxCgmMgDl = try container.decode(Double.self, forKey: .maxCgmMgDl)
    }
}

extension LightweightNode: Decodable {
    private enum CodingKeys: String, CodingKey {
        case nodeID = "node_id"
        case isLeaf = "is_leaf"
        case featureIndex = "feature_index"
        case threshold
        case defaultLeft = "default_left"
        case missingType = "missing_type"
        case decisionType = "decision_type"
        case leftChild = "left_child"
        case rightChild = "right_child"
        case leafValue = "leaf_value"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        nodeID = try container.decode(Int.self, forKey: .nodeID)
        isLeaf = try container.decode(Bool.self, forKey: .isLeaf)
        featureIndex = try container.decodeIfPresent(Int.self, forKey: .featureIndex)
        threshold = try container.decodeIfPresent(Double.self, forKey: .threshold)
        defaultLeft = try container.decodeIfPresent(Bool.self, forKey: .defaultLeft)
        missingType = try container.decodeIfPresent(String.self, forKey: .missingType)
        decisionType = try container.decodeIfPresent(String.self, forKey: .decisionType)
        leftChild = try container.decodeIfPresent(Int.self, forKey: .leftChild)
        rightChild = try container.decodeIfPresent(Int.self, forKey: .rightChild)
        leafValue = try container.decodeIfPresent(Double.self, forKey: .leafValue)
    }
}

extension LightweightTree: Decodable {}
extension TreeBooster: Decodable {
    private enum CodingKeys: String, CodingKey {
        case baseScore = "base_score"
        case learningRate = "learning_rate"
        case trainingLearningRate = "training_learning_rate"
        case shrinkageFoldedIntoLeaves = "shrinkage_folded_into_leaves"
        case trees
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        baseScore = try container.decode(Double.self, forKey: .baseScore)
        learningRate = try container.decode(Double.self, forKey: .learningRate)
        trainingLearningRate = try container.decode(Double.self, forKey: .trainingLearningRate)
        shrinkageFoldedIntoLeaves = try container.decode(Bool.self, forKey: .shrinkageFoldedIntoLeaves)
        trees = try container.decode([LightweightTree].self, forKey: .trees)
    }
}

extension QuantileHead: Decodable {}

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
            } else if let sentinel = artifact.missingSentinel {
                features.append(sentinel)
            } else {
                features.append(.nan)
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
