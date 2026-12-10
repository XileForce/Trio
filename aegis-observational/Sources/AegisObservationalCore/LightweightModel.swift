import Foundation

public enum LightweightModelLimits {
    public static let maxArtifactBytes = 16 * 1024 * 1024
    public static let maxTotalNodes = 1_000_000
    public static let maxNodesPerTree = 65_536
    public static let maxDepth = 64
    public static let maxFeatures = 128
    public static let researchOnlyApproval = "research_only_unapproved"

    public static func enforce(totalNodes: Int) throws {
        if totalNodes > maxTotalNodes {
            throw LightweightModelError.bounds("total_nodes")
        }
    }

    public static func enforce(nodesInTree: Int) throws {
        if nodesInTree > maxNodesPerTree {
            throw LightweightModelError.bounds("node_count")
        }
    }
}

extension LightweightModelError {
    /// Phrase the shared malformed-fixture contract expects to see.
    public var contractNote: String {
        switch self {
        case .bounds("artifact_bytes"):
            return "MAX_ARTIFACT_BYTES"
        case .bounds("node_count"):
            return "MAX_NODES_PER_TREE"
        case .bounds("total_nodes"):
            return "MAX_TOTAL_NODES"
        case .bounds("depth"):
            return "MAX_TREE_DEPTH"
        case .malformed("tree_cycle_or_index"):
            return "cycle"
        case .malformed("unreachable_node"):
            return "unreachable"
        case .malformed("decision_type"):
            return "decision_type"
        case .malformed("categorical"):
            return "categorical"
        case .malformed("nan_threshold"), .malformed("non_finite_scalar"), .malformed("non_finite_impute"), .malformed("non_finite_scaler"):
            return "not finite"
        case .malformed("calibration_method"):
            return "calibration method"
        case .malformed("calibration_ordering"):
            return "calibration ordering"
        case .hashMismatch:
            return "integrity_sha256"
        case .malformed("treatment_claim"):
            return "treatment authorization"
        case .malformed(let detail):
            return detail
        case .bounds(let detail):
            return detail
        case .unsupportedFamily(let family):
            return family
        case .featureCountMismatch:
            return "feature_count"
        }
    }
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

public struct FeatureBound: Equatable, Sendable {
    public var lower: Double
    public var upper: Double

    public init(lower: Double, upper: Double) {
        self.lower = lower
        self.upper = upper
    }
}

/// Optional request context for `aegis.abstention.v1`.
/// A declared condition whose value is missing abstains. Undeclared conditions are not inferred.
public struct EvaluationContext: Equatable, Sendable {
    public var inputSchemaVersion: String?
    public var dataAgeSeconds: Double?
    public var observationStalenessSeconds: Double?
    public var eligibilityFlags: Set<String>

    public init(
        inputSchemaVersion: String? = nil,
        dataAgeSeconds: Double? = nil,
        observationStalenessSeconds: Double? = nil,
        eligibilityFlags: Set<String> = []
    ) {
        self.inputSchemaVersion = inputSchemaVersion
        self.dataAgeSeconds = dataAgeSeconds
        self.observationStalenessSeconds = observationStalenessSeconds
        self.eligibilityFlags = eligibilityFlags
    }

    public static let unspecified = EvaluationContext()
}

public struct AbstentionSpec: Equatable, Sendable {
    public var minFiniteFeatures: Int
    public var maxMissingFraction: Double
    public var minCgmMgDl: Double
    public var maxCgmMgDl: Double
    public var schemaVersion: String?
    public var requiredInputSchemaVersion: String?
    public var maxDataAgeSeconds: Double?
    public var maxObservationStalenessSeconds: Double?
    public var maxIntervalWidthMgDl: Double?
    public var oodFeatureBounds: [String: FeatureBound]?
    public var requiredEligibilityFlags: [String]?
    public var supportedConditions: [String]?
    public var unsupportedRequiredConditions: [String]?
    public var declaredCompleteness: String?
    /// Keys present in the source JSON. Absent keys stay out of the integrity digest.
    var canonicalKeys: Set<String>

    public init(
        minFiniteFeatures: Int,
        maxMissingFraction: Double,
        minCgmMgDl: Double,
        maxCgmMgDl: Double,
        schemaVersion: String? = nil,
        requiredInputSchemaVersion: String? = nil,
        maxDataAgeSeconds: Double? = nil,
        maxObservationStalenessSeconds: Double? = nil,
        maxIntervalWidthMgDl: Double? = nil,
        oodFeatureBounds: [String: FeatureBound]? = nil,
        requiredEligibilityFlags: [String]? = nil,
        supportedConditions: [String]? = nil,
        unsupportedRequiredConditions: [String]? = nil,
        declaredCompleteness: String? = nil
    ) {
        self.minFiniteFeatures = minFiniteFeatures
        self.maxMissingFraction = maxMissingFraction
        self.minCgmMgDl = minCgmMgDl
        self.maxCgmMgDl = maxCgmMgDl
        self.schemaVersion = schemaVersion
        self.requiredInputSchemaVersion = requiredInputSchemaVersion
        self.maxDataAgeSeconds = maxDataAgeSeconds
        self.maxObservationStalenessSeconds = maxObservationStalenessSeconds
        self.maxIntervalWidthMgDl = maxIntervalWidthMgDl
        self.oodFeatureBounds = oodFeatureBounds
        self.requiredEligibilityFlags = requiredEligibilityFlags
        self.supportedConditions = supportedConditions
        self.unsupportedRequiredConditions = unsupportedRequiredConditions
        self.declaredCompleteness = declaredCompleteness
        var keys: Set<String> = [
            "max_cgm_mg_dl", "max_missing_fraction", "min_cgm_mg_dl", "min_finite_features",
        ]
        if schemaVersion != nil { keys.insert("schema_version") }
        if requiredInputSchemaVersion != nil { keys.insert("required_input_schema_version") }
        if maxDataAgeSeconds != nil { keys.insert("max_data_age_seconds") }
        if maxObservationStalenessSeconds != nil { keys.insert("max_observation_staleness_seconds") }
        if maxIntervalWidthMgDl != nil { keys.insert("max_interval_width_mg_dl") }
        if oodFeatureBounds != nil { keys.insert("ood_feature_bounds") }
        if requiredEligibilityFlags != nil { keys.insert("required_eligibility_flags") }
        if supportedConditions != nil { keys.insert("supported_conditions") }
        if unsupportedRequiredConditions != nil { keys.insert("unsupported_required_conditions") }
        if declaredCompleteness != nil { keys.insert("research_runtime_completeness") }
        self.canonicalKeys = keys
    }

    /// Conditions a complete `aegis.abstention.v1` block declares, in contract order.
    public var omittedConditions: [String] {
        var names: [String] = []
        if requiredInputSchemaVersion == nil { names.append("input_schema_version") }
        if maxDataAgeSeconds == nil { names.append("data_freshness") }
        if maxObservationStalenessSeconds == nil { names.append("observation_staleness") }
        if requiredEligibilityFlags == nil { names.append("model_eligibility_flags") }
        if maxIntervalWidthMgDl == nil { names.append("forecast_uncertainty_width") }
        if oodFeatureBounds == nil { names.append("ood_feature_bounds") }
        return names
    }

    public var researchRuntimeCompleteness: String {
        if let unsupported = unsupportedRequiredConditions, unsupported.isEmpty == false {
            return "incomplete_research_runtime"
        }
        if omittedConditions.isEmpty == false {
            return "incomplete_research_runtime"
        }
        return declaredCompleteness ?? "complete_for_declared_contract"
    }
}

public struct LightweightPrediction: Equatable, Sendable {
    public var pointMgDl: Double?
    public var quantiles: [String: Double]
    public var abstained: Bool
    public var abstentionReason: String?
    public var runtimeStatus: String
    public var researchRuntimeCompleteness: String
    public var omittedConditions: [String]
    public var unsupportedRequiredConditions: [String]

    public var q05: Double? { quantiles["0.05"] }
    public var q95: Double? { quantiles["0.95"] }

    public init(
        pointMgDl: Double?,
        quantiles: [String: Double],
        abstained: Bool,
        abstentionReason: String?,
        runtimeStatus: String = "incomplete_research_runtime",
        researchRuntimeCompleteness: String = "incomplete_research_runtime",
        omittedConditions: [String] = [],
        unsupportedRequiredConditions: [String] = []
    ) {
        self.pointMgDl = pointMgDl
        self.quantiles = quantiles
        self.abstained = abstained
        self.abstentionReason = abstentionReason
        self.runtimeStatus = runtimeStatus
        self.researchRuntimeCompleteness = researchRuntimeCompleteness
        self.omittedConditions = omittedConditions
        self.unsupportedRequiredConditions = unsupportedRequiredConditions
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
    /// Present only when the export wrote it. Successful parsing is not treatment approval.
    public var approvalStatus: String?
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
        approvalStatus: String? = nil,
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
        self.approvalStatus = approvalStatus
        self.ridge = ridge
        self.trees = trees
        self.quantileHeads = quantileHeads
        self.integritySHA256 = integritySHA256
    }

    public func sealed() throws -> LightweightModelArtifact {
        try sealed(profile: { _, _ in })
    }

    func sealed(profile: (String, Double) -> Void) throws -> LightweightModelArtifact {
        var tick = ContinuousClock.now
        try validateStructure()
        profile("seal_validation", OfflineResearchVerification.elapsed(tick))
        var copy = self
        copy.integritySHA256 = ""
        tick = .now
        let body = try copy.canonicalBody()
        profile("seal_encoding", OfflineResearchVerification.elapsed(tick))
        tick = .now
        copy.integritySHA256 = SHA256Digest.hex(Data(body.utf8))
        profile("seal_sha256", OfflineResearchVerification.elapsed(tick))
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

    public func predict(
        _ features: [Double],
        context: EvaluationContext = .unspecified
    ) throws -> LightweightPrediction {
        try predict(features.map { value -> Double? in
            if value.isNaN { return nil }
            if let missingSentinel, value == missingSentinel { return nil }
            return value
        }, context: context)
    }

    public func predict(
        _ features: [Double?],
        context: EvaluationContext = .unspecified
    ) throws -> LightweightPrediction {
        try validateIntegrity()
        return try predictWithoutIntegrity(features, context: context)
    }

    func predictWithoutIntegrity(
        _ features: [Double?],
        context: EvaluationContext
    ) throws -> LightweightPrediction {
        guard features.count == featureNames.count else {
            throw LightweightModelError.featureCountMismatch(features.count, featureNames.count)
        }
        if let reason = preAbstain(features, context: context) {
            return finish(abstained(reason))
        }
        let calibrated = try calibratedQuantiles(features)
        return assemble(calibrated, features: features, context: context)
    }

    func calibratedQuantiles(_ features: [Double?]) throws -> (Double, Double, Double) {
        switch modelFamily {
        case "ridge_ar":
            let point = try ridgePoint(features)
            return try applyCalibration(point: point, q05: point, q95: point)
        case "lightgbm_direct":
            let point = try boosterScore(try requireTrees(), features)
            let raw05 = try boosterScore(try requireHead("0.05"), features)
            let raw95 = try boosterScore(try requireHead("0.95"), features)
            return try applyCalibration(
                point: point,
                q05: min(raw05, point),
                q95: max(raw95, point)
            )
        case "lightgbm_hybrid_ridge":
            let statistical = try ridgePoint(features)
            let residual = try boosterScore(try requireTrees(), features)
            let raw05 = try boosterScore(try requireHead("0.05"), features)
            let raw95 = try boosterScore(try requireHead("0.95"), features)
            return try applyCalibration(
                point: statistical + residual,
                q05: statistical + min(raw05, residual),
                q95: statistical + max(raw95, residual)
            )
        default:
            throw LightweightModelError.unsupportedFamily(modelFamily)
        }
    }

    func assemble(
        _ calibrated: (Double, Double, Double),
        features: [Double?],
        context: EvaluationContext
    ) -> LightweightPrediction {
        if let reason = preAbstain(features, context: context) {
            return finish(abstained(reason))
        }
        if let reason = postAbstain(q05: calibrated.1, q95: calibrated.2) {
            return finish(abstained(reason))
        }
        return finish(publish(calibrated))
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
        try validateIntegrity(profile: { _, _ in })
    }

    func validateIntegrity(profile: (String, Double) -> Void) throws {
        var tick = ContinuousClock.now
        try validateStructure()
        profile("integrity_topology", OfflineResearchVerification.elapsed(tick))
        tick = .now
        let body = try canonicalBody()
        profile("integrity_reencode", OfflineResearchVerification.elapsed(tick))
        tick = .now
        guard integritySHA256.isEmpty == false, SHA256Digest.hex(Data(body.utf8)) == integritySHA256 else {
            throw LightweightModelError.hashMismatch
        }
        profile("sha256", OfflineResearchVerification.elapsed(tick))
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
            guard means.allSatisfy(\.isFinite), stds.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
                throw LightweightModelError.malformed("non_finite_scaler")
            }
        default:
            throw LightweightModelError.malformed("scaler")
        }
        try validateCalibration()
        try validateAbstention()
        try validateApproval()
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
        var totalNodes = 0
        var boosters: [TreeBooster] = []
        if let trees {
            boosters.append(trees)
        }
        for key in quantileHeads.keys.sorted() {
            boosters.append(quantileHeads[key]!.trees)
        }
        for booster in boosters {
            for tree in booster.trees {
                try LightweightModelLimits.enforce(nodesInTree: tree.nodes.count)
                totalNodes += tree.nodes.count
            }
        }
        try LightweightModelLimits.enforce(totalNodes: totalNodes)
        for booster in boosters {
            try Self.validate(booster, featureCount: featureNames.count)
        }
    }

    private func validateApproval() throws {
        guard let approvalStatus else { return }
        guard approvalStatus == LightweightModelLimits.researchOnlyApproval else {
            throw LightweightModelError.malformed("treatment_claim")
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
        case "none", "additive":
            if let qHat = calibration.qHat {
                guard qHat.isFinite else { throw LightweightModelError.malformed("calibration") }
            }
        case "fixed_offset":
            if let qHat = calibration.qHat {
                guard qHat.isFinite else { throw LightweightModelError.malformed("calibration") }
            }
            guard calibration.lowerOffset <= calibration.upperOffset else {
                throw LightweightModelError.malformed("calibration_ordering")
            }
        case "split_conformal":
            guard let qHat = calibration.qHat, qHat.isFinite, qHat >= 0 else {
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

    static func validate(_ booster: TreeBooster, featureCount: Int) throws {
        guard booster.baseScore.isFinite, booster.learningRate.isFinite, booster.trainingLearningRate.isFinite else {
            throw LightweightModelError.malformed("non_finite_scalar")
        }
        guard booster.shrinkageFoldedIntoLeaves else {
            throw LightweightModelError.malformed("shrinkage_not_folded")
        }
        for tree in booster.trees {
            try validate(tree, featureCount: featureCount)
        }
    }

    private static func validate(_ tree: LightweightTree, featureCount: Int) throws {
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
        try walkStructure(0, depth: 0, byID: byID, seen: &seen, stack: [], featureCount: featureCount)
        if seen.count != byID.count {
            throw LightweightModelError.malformed("unreachable_node")
        }
    }

    private static func walkStructure(
        _ nodeID: Int,
        depth: Int,
        byID: [Int: LightweightNode],
        seen: inout Set<Int>,
        stack: [Int],
        featureCount: Int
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
        if node.decisionType == "==" {
            throw LightweightModelError.malformed("categorical")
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
        guard feature >= 0, feature < featureCount else {
            throw LightweightModelError.bounds("feature_index")
        }
        var next = stack
        next.append(nodeID)
        try walkStructure(left, depth: depth + 1, byID: byID, seen: &seen, stack: next, featureCount: featureCount)
        try walkStructure(right, depth: depth + 1, byID: byID, seen: &seen, stack: next, featureCount: featureCount)
    }

    func preAbstain(_ features: [Double?], context: EvaluationContext) -> String? {
        if let unsupported = abstention.unsupportedRequiredConditions, unsupported.isEmpty == false {
            return "incomplete_research_runtime"
        }
        if let required = abstention.requiredInputSchemaVersion {
            guard context.inputSchemaVersion == required else {
                return "unsupported_input_schema"
            }
        }
        if let maxAge = abstention.maxDataAgeSeconds {
            guard let age = context.dataAgeSeconds, age.isFinite, age <= maxAge else {
                return "stale_data_freshness"
            }
        }
        if let maxStale = abstention.maxObservationStalenessSeconds {
            guard let stale = context.observationStalenessSeconds, stale.isFinite, stale <= maxStale else {
                return "stale_observation"
            }
        }
        if let requiredFlags = abstention.requiredEligibilityFlags {
            for flag in requiredFlags where context.eligibilityFlags.contains(flag) == false {
                return "ineligible_model_context"
            }
        }
        let finite = features.reduce(0) { $0 + (isMissing($1) ? 0 : 1) }
        let missing = features.count - finite
        if finite < abstention.minFiniteFeatures || Double(missing) / Double(features.count) > abstention.maxMissingFraction {
            return "missing_features"
        }
        let cgmIndex = featureNames.firstIndex(of: "bg_now") ?? 0
        let cgm = features[cgmIndex]
        if isMissing(cgm) == false, let cgm {
            if cgm < abstention.minCgmMgDl || cgm > abstention.maxCgmMgDl {
                return "cgm_out_of_range"
            }
        }
        if let bounds = abstention.oodFeatureBounds {
            for (index, name) in featureNames.enumerated() {
                guard let bound = bounds[name], let value = features[index], isMissing(value) == false else { continue }
                if value < bound.lower || value > bound.upper {
                    return "ood_feature_value"
                }
            }
        }
        return nil
    }

    func postAbstain(q05: Double, q95: Double) -> String? {
        guard let maxWidth = abstention.maxIntervalWidthMgDl else { return nil }
        if (q95 - q05) > maxWidth {
            return "excessive_forecast_uncertainty"
        }
        return nil
    }

    func ridgePoint(_ features: [Double?]) throws -> Double {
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

    func isMissing(_ value: Double?) -> Bool {
        guard let value else { return true }
        if value.isNaN { return true }
        if let missingSentinel, value == missingSentinel { return true }
        return false
    }

    func applyCalibration(point: Double, q05: Double, q95: Double) throws -> (Double, Double, Double) {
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

    func publish(_ values: (Double, Double, Double)) -> LightweightPrediction {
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

    func abstained(_ reason: String) -> LightweightPrediction {
        LightweightPrediction(pointMgDl: nil, quantiles: [:], abstained: true, abstentionReason: reason)
    }

    func finish(_ prediction: LightweightPrediction) -> LightweightPrediction {
        var copy = prediction
        copy.runtimeStatus = abstention.researchRuntimeCompleteness
        copy.researchRuntimeCompleteness = abstention.researchRuntimeCompleteness
        copy.omittedConditions = abstention.omittedConditions
        copy.unsupportedRequiredConditions = abstention.unsupportedRequiredConditions ?? []
        return copy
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
        if let approvalStatus {
            pairs.append(("approval_status", .string(approvalStatus)))
        }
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
        var pairs: [(String, PythonCanonicalJSON.Value)] = []
        func add(_ key: String, _ value: PythonCanonicalJSON.Value) {
            if canonicalKeys.contains(key) {
                pairs.append((key, value))
            }
        }
        add("max_cgm_mg_dl", try PythonCanonicalJSON.finiteDouble(maxCgmMgDl))
        if let maxDataAgeSeconds {
            add("max_data_age_seconds", try PythonCanonicalJSON.finiteDouble(maxDataAgeSeconds))
        }
        if let maxIntervalWidthMgDl {
            add("max_interval_width_mg_dl", try PythonCanonicalJSON.finiteDouble(maxIntervalWidthMgDl))
        }
        add("max_missing_fraction", try PythonCanonicalJSON.finiteDouble(maxMissingFraction))
        if let maxObservationStalenessSeconds {
            add("max_observation_staleness_seconds", try PythonCanonicalJSON.finiteDouble(maxObservationStalenessSeconds))
        }
        add("min_cgm_mg_dl", try PythonCanonicalJSON.finiteDouble(minCgmMgDl))
        add("min_finite_features", .int(minFiniteFeatures))
        if let bounds = oodFeatureBounds {
            let entries: [(String, PythonCanonicalJSON.Value)] = try bounds.keys.sorted().map { key in
                let bound = bounds[key]!
                return (
                    key,
                    .array([
                        try PythonCanonicalJSON.finiteDouble(bound.lower),
                        try PythonCanonicalJSON.finiteDouble(bound.upper),
                    ])
                )
            }
            add("ood_feature_bounds", .object(entries))
        }
        if let requiredEligibilityFlags {
            add("required_eligibility_flags", .array(requiredEligibilityFlags.map { .string($0) }))
        }
        if let requiredInputSchemaVersion {
            add("required_input_schema_version", .string(requiredInputSchemaVersion))
        }
        if let declaredCompleteness {
            add("research_runtime_completeness", .string(declaredCompleteness))
        }
        if let schemaVersion {
            add("schema_version", .string(schemaVersion))
        }
        if let supportedConditions {
            add("supported_conditions", .array(supportedConditions.map { .string($0) }))
        }
        if let unsupportedRequiredConditions {
            add("unsupported_required_conditions", .array(unsupportedRequiredConditions.map { .string($0) }))
        }
        return .object(pairs)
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
        case approvalStatus = "approval_status"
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
        approvalStatus = try container.decodeIfPresent(String.self, forKey: .approvalStatus)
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
        case schemaVersion = "schema_version"
        case requiredInputSchemaVersion = "required_input_schema_version"
        case maxDataAgeSeconds = "max_data_age_seconds"
        case maxObservationStalenessSeconds = "max_observation_staleness_seconds"
        case maxIntervalWidthMgDl = "max_interval_width_mg_dl"
        case oodFeatureBounds = "ood_feature_bounds"
        case requiredEligibilityFlags = "required_eligibility_flags"
        case supportedConditions = "supported_conditions"
        case unsupportedRequiredConditions = "unsupported_required_conditions"
        case declaredCompleteness = "research_runtime_completeness"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        minFiniteFeatures = try container.decode(Int.self, forKey: .minFiniteFeatures)
        maxMissingFraction = try container.decode(Double.self, forKey: .maxMissingFraction)
        minCgmMgDl = try container.decode(Double.self, forKey: .minCgmMgDl)
        maxCgmMgDl = try container.decode(Double.self, forKey: .maxCgmMgDl)
        schemaVersion = try container.decodeIfPresent(String.self, forKey: .schemaVersion)
        requiredInputSchemaVersion = try container.decodeIfPresent(String.self, forKey: .requiredInputSchemaVersion)
        maxDataAgeSeconds = try container.decodeIfPresent(Double.self, forKey: .maxDataAgeSeconds)
        maxObservationStalenessSeconds = try container.decodeIfPresent(Double.self, forKey: .maxObservationStalenessSeconds)
        maxIntervalWidthMgDl = try container.decodeIfPresent(Double.self, forKey: .maxIntervalWidthMgDl)
        if let rawBounds = try container.decodeIfPresent([String: [Double]].self, forKey: .oodFeatureBounds) {
            var bounds: [String: FeatureBound] = [:]
            for (name, pair) in rawBounds {
                guard pair.count == 2 else { throw LightweightModelError.malformed("ood_feature_bounds") }
                bounds[name] = FeatureBound(lower: pair[0], upper: pair[1])
            }
            oodFeatureBounds = bounds
        } else {
            oodFeatureBounds = nil
        }
        requiredEligibilityFlags = try container.decodeIfPresent([String].self, forKey: .requiredEligibilityFlags)
        supportedConditions = try container.decodeIfPresent([String].self, forKey: .supportedConditions)
        unsupportedRequiredConditions = try container.decodeIfPresent([String].self, forKey: .unsupportedRequiredConditions)
        declaredCompleteness = try container.decodeIfPresent(String.self, forKey: .declaredCompleteness)
        var keys: Set<String> = [
            "max_cgm_mg_dl", "max_missing_fraction", "min_cgm_mg_dl", "min_finite_features",
        ]
        for key in container.allKeys {
            if let name = key.stringValue as String? {
                keys.insert(name)
            }
        }
        canonicalKeys = keys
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
        if artifactData.count > LightweightModelLimits.maxArtifactBytes {
            throw LightweightModelError.bounds("artifact_bytes")
        }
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
