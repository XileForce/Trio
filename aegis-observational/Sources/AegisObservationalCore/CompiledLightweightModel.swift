import Foundation

struct FlatTreeNode: Sendable {
    var featureIndex: Int
    var threshold: Double
    var defaultLeft: Bool
    var missingCode: UInt8
    var left: Int
    var right: Int
    var leafValue: Double
    var isLeaf: Bool
}

struct FlatTree: Sendable {
    var nodes: [FlatTreeNode]
    var root: Int
}

struct CompiledBooster: Sendable {
    var baseScore: Double
    var learningRate: Double
    var trees: [FlatTree]
}

/// Immutable evaluator. Structure, limits, and SHA-256 are checked once in `init`.
/// Prediction walks flat node arrays and does not re-hash or look up dictionaries.
public final class CompiledLightweightModel: Sendable {
    public let artifact: LightweightModelArtifact
    public let nodeCount: Int
    private let point: CompiledBooster?
    private let lower: CompiledBooster?
    private let upper: CompiledBooster?

    public convenience init(artifact: LightweightModelArtifact) throws {
        try self.init(artifact: artifact, profile: { _, _ in })
    }

    init(artifact: LightweightModelArtifact, profile: (String, Double) -> Void) throws {
        try artifact.validateIntegrity(profile: profile)
        let tick = ContinuousClock.now
        self.artifact = artifact
        self.point = artifact.trees.map(Self.compile)
        self.lower = artifact.quantileHeads["0.05"].map { Self.compile($0.trees) }
        self.upper = artifact.quantileHeads["0.95"].map { Self.compile($0.trees) }
        var count = point?.trees.reduce(0) { $0 + $1.nodes.count } ?? 0
        count += lower?.trees.reduce(0) { $0 + $1.nodes.count } ?? 0
        count += upper?.trees.reduce(0) { $0 + $1.nodes.count } ?? 0
        self.nodeCount = count
        profile("flat_compile", OfflineResearchVerification.elapsed(tick))
    }

    public convenience init(artifactData: Data) throws {
        try self.init(artifactData: artifactData, profile: { _, _ in })
    }

    convenience init(artifactData: Data, profile: (String, Double) -> Void) throws {
        if artifactData.count > LightweightModelLimits.maxArtifactBytes {
            throw LightweightModelError.bounds("artifact_bytes")
        }
        let tick = ContinuousClock.now
        let decoded: LightweightModelArtifact
        do {
            decoded = try JSONDecoder().decode(LightweightModelArtifact.self, from: artifactData)
        } catch let error as LightweightModelError {
            throw error
        } catch {
            throw LightweightModelError.malformed("undecodable")
        }
        profile("decode", OfflineResearchVerification.elapsed(tick))
        try self.init(artifact: decoded, profile: profile)
    }

    /// A replacement artifact is a new compiled model. The previous value is not mutated.
    public static func replacing(data: Data) throws -> CompiledLightweightModel {
        try CompiledLightweightModel(artifactData: data)
    }

    public func predict(
        _ features: [Double],
        context: EvaluationContext = .unspecified
    ) throws -> LightweightPrediction {
        try predict(features.map { value -> Double? in
            if value.isNaN { return nil }
            if let missingSentinel = artifact.missingSentinel, value == missingSentinel { return nil }
            return value
        }, context: context)
    }

    public func predict(
        _ features: [Double?],
        context: EvaluationContext = .unspecified
    ) throws -> LightweightPrediction {
        guard features.count == artifact.featureNames.count else {
            throw LightweightModelError.featureCountMismatch(features.count, artifact.featureNames.count)
        }
        if let reason = artifact.preAbstain(features, context: context) {
            return artifact.finish(artifact.abstained(reason))
        }
        let calibrated = try calibratedQuantiles(features)
        if let reason = artifact.postAbstain(q05: calibrated.1, q95: calibrated.2) {
            return artifact.finish(artifact.abstained(reason))
        }
        return artifact.finish(artifact.publish(calibrated))
    }

    public func pointTreeLeaf(treeIndex: Int, features: [Double?]) throws -> Double {
        guard let point else { throw LightweightModelError.malformed("trees_missing") }
        guard point.trees.indices.contains(treeIndex) else {
            throw LightweightModelError.bounds("tree_index")
        }
        return try Self.score(point.trees[treeIndex], features: features, missingSentinel: artifact.missingSentinel)
    }

    func rawResearchBooster(_ features: [Double?]) throws -> Double {
        guard features.count == artifact.featureNames.count else {
            throw LightweightModelError.featureCountMismatch(features.count, artifact.featureNames.count)
        }
        return try score(requirePoint(), features)
    }

    func rawResearchHeads(_ features: [Double?]) throws -> (Double, Double, Double) {
        (try rawResearchBooster(features), try score(requireLower(), features), try score(requireUpper(), features))
    }

    private func calibratedQuantiles(_ features: [Double?]) throws -> (Double, Double, Double) {
        switch artifact.modelFamily {
        case "ridge_ar":
            let value = try artifact.ridgePoint(features)
            return try artifact.applyCalibration(point: value, q05: value, q95: value)
        case "lightgbm_direct":
            let value = try score(try requirePoint(), features)
            let raw05 = try score(try requireLower(), features)
            let raw95 = try score(try requireUpper(), features)
            return try artifact.applyCalibration(
                point: value,
                q05: min(raw05, value),
                q95: max(raw95, value)
            )
        case "lightgbm_hybrid_ridge":
            let statistical = try artifact.ridgePoint(features)
            let residual = try score(try requirePoint(), features)
            let raw05 = try score(try requireLower(), features)
            let raw95 = try score(try requireUpper(), features)
            return try artifact.applyCalibration(
                point: statistical + residual,
                q05: statistical + min(raw05, residual),
                q95: statistical + max(raw95, residual)
            )
        default:
            throw LightweightModelError.unsupportedFamily(artifact.modelFamily)
        }
    }

    private func requirePoint() throws -> CompiledBooster {
        guard let point else { throw LightweightModelError.malformed("trees_missing") }
        return point
    }

    private func requireLower() throws -> CompiledBooster {
        guard let lower else { throw LightweightModelError.malformed("quantile_head") }
        return lower
    }

    private func requireUpper() throws -> CompiledBooster {
        guard let upper else { throw LightweightModelError.malformed("quantile_head") }
        return upper
    }

    private func score(_ booster: CompiledBooster, _ features: [Double?]) throws -> Double {
        try Self.score(booster, features, missingSentinel: artifact.missingSentinel)
    }

    static func score(_ booster: CompiledBooster, _ features: [Double?], missingSentinel: Double? = nil) throws -> Double {
        var total = booster.baseScore
        for tree in booster.trees {
            total += booster.learningRate * (try score(tree, features: features, missingSentinel: missingSentinel))
        }
        return total
    }

    private static func score(_ tree: FlatTree, features: [Double?], missingSentinel: Double?) throws -> Double {
        var index = tree.root
        var depth = 0
        var seen: Set<Int> = []
        while true {
            if depth > LightweightModelLimits.maxDepth {
                throw LightweightModelError.bounds("depth")
            }
            guard seen.insert(index).inserted, tree.nodes.indices.contains(index) else {
                throw LightweightModelError.malformed("tree_cycle_or_index")
            }
            let node = tree.nodes[index]
            if node.isLeaf {
                return node.leafValue
            }
            let raw = node.featureIndex < features.count ? features[node.featureIndex] : nil
            let goLeft = try branchLeft(node: node, value: raw, missingSentinel: missingSentinel)
            index = goLeft ? node.left : node.right
            depth += 1
        }
    }

    private static func branchLeft(node: FlatTreeNode, value: Double?, missingSentinel: Double?) throws -> Bool {
        let missing = value.map { $0.isNaN || $0 == missingSentinel } ?? true
        switch node.missingCode {
        case 0:
            if missing { return node.defaultLeft }
            return value! <= node.threshold
        case 1:
            let substituted = missing ? 0 : value!
            return substituted <= node.threshold
        case 2:
            let substituted = missing ? 0 : value!
            if abs(substituted) <= 1e-35 { return node.defaultLeft }
            return substituted <= node.threshold
        default:
            throw LightweightModelError.malformed("missing_type")
        }
    }

    static func compile(_ booster: TreeBooster) -> CompiledBooster {
        CompiledBooster(
            baseScore: booster.baseScore,
            learningRate: booster.learningRate,
            trees: booster.trees.map(compile)
        )
    }

    private static func compile(_ tree: LightweightTree) -> FlatTree {
        var idToIndex: [Int: Int] = [:]
        for (index, node) in tree.nodes.enumerated() {
            idToIndex[node.nodeID] = index
        }
        let nodes = tree.nodes.map { node in
            FlatTreeNode(
                featureIndex: node.featureIndex ?? 0,
                threshold: node.threshold ?? 0,
                defaultLeft: node.defaultLeft ?? false,
                missingCode: missingCode(node.missingType),
                left: node.leftChild.flatMap { idToIndex[$0] } ?? 0,
                right: node.rightChild.flatMap { idToIndex[$0] } ?? 0,
                leafValue: node.leafValue ?? 0,
                isLeaf: node.isLeaf
            )
        }
        return FlatTree(nodes: nodes, root: idToIndex[0] ?? 0)
    }

    private static func missingCode(_ value: String?) -> UInt8 {
        switch value {
        case "None": return 1
        case "Zero": return 2
        default: return 0
        }
    }
}
