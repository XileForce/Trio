import Foundation

public struct CompiledResearchPoint: Sendable {
    struct Payload: Codable {
        let version: String
        let provenance: String
        let precision: String
        let artifactID: String
        let schemaID: String
        let semanticNames: [String]
        let booster: SyntheticNumericBooster
    }

    static let version = "aegis.synthetic_point.v1"
    public let artifactID: String
    public let schemaID: String
    public let names: [String]
    public let sha256: String
    public let nodeCount: Int
    private let booster: CompiledBooster

    public init(data: Data, expectedSHA256: String, schemaID: String, names: [String]) throws {
        try self.init(data: data, expectedSHA256: expectedSHA256, schemaID: schemaID, names: names, profile: { _, _ in })
    }

    init(data: Data, expectedSHA256: String, schemaID: String, names: [String],
         profile: (String, Double) -> Void) throws {
        var tick = ContinuousClock.now
        guard data.count <= LightweightModelLimits.maxArtifactBytes else {
            throw LightweightModelError.bounds("artifact_bytes")
        }
        guard SHA256Digest.hex(data) == expectedSHA256 else { throw LightweightModelError.hashMismatch }
        profile("sha256", OfflineResearchVerification.elapsed(tick))
        tick = .now
        let payload: Payload
        do { payload = try JSONDecoder().decode(Payload.self, from: data) }
        catch { throw LightweightModelError.malformed("point_artifact_decode") }
        profile("decode", OfflineResearchVerification.elapsed(tick))
        tick = .now
        let model = payload.booster
        guard payload.version == Self.version, payload.provenance == "engineering_synthetic_only",
              payload.precision == "float32_inputs_float64_tree", model.objective == "regression",
              !payload.artifactID.isEmpty, !schemaID.isEmpty, payload.schemaID == schemaID,
              payload.semanticNames == names, !names.isEmpty, names.count <= LightweightModelLimits.maxFeatures,
              Set(names).count == names.count, !names.contains(""),
              model.names == names || model.names == names.indices.map({ "Column_\($0)" }) else {
            throw LightweightModelError.malformed("point_artifact_schema")
        }
        var count = 0
        for tree in model.trees {
            try LightweightModelLimits.enforce(nodesInTree: tree.count)
            count += tree.count
        }
        try LightweightModelLimits.enforce(totalNodes: count)
        profile("integrity_metadata", OfflineResearchVerification.elapsed(tick))
        tick = .now
        let validated = try model.booster()
        for tree in validated.trees {
            var parents = Set<Int>()
            for node in tree.nodes where !node.isLeaf {
                guard let left = node.leftChild, let right = node.rightChild,
                      left != 0, right != 0, parents.insert(left).inserted, parents.insert(right).inserted else {
                    throw LightweightModelError.malformed("point_artifact_topology")
                }
            }
        }
        try LightweightModelArtifact.validate(validated, featureCount: names.count)
        profile("topology", OfflineResearchVerification.elapsed(tick))
        tick = .now
        self.booster = CompiledLightweightModel.compile(validated)
        profile("flat_compile", OfflineResearchVerification.elapsed(tick))
        self.artifactID = payload.artifactID
        self.schemaID = schemaID
        self.names = names
        self.sha256 = expectedSHA256
        self.nodeCount = count
    }

    public func predictPoint(_ values: [Double?]) throws -> Double {
        guard values.count == names.count else {
            throw LightweightModelError.featureCountMismatch(values.count, names.count)
        }
        return try CompiledLightweightModel.score(booster, values.map { $0.map { Double(Float($0)) } })
    }

    func scorePreparedFloat32(_ values: [Double?]) throws -> Double {
        try CompiledLightweightModel.score(booster, values)
    }

    public func predictQuantiles(_ values: [Double?]) throws -> Never {
        throw LightweightModelError.malformed("point_only_no_quantiles")
    }

    static func payload(identity: String, schemaID: String, names: [String], booster: SyntheticNumericBooster) -> Payload {
        Payload(version: version, provenance: "engineering_synthetic_only", precision: "float32_inputs_float64_tree",
                artifactID: identity, schemaID: schemaID, semanticNames: names, booster: booster)
    }

    static func synthetic(identity: String, schemaID: String, names: [String], trees: [LightweightTree]) throws -> Self {
        let booster = SyntheticNumericBooster(objective: "regression", names: names.indices.map { "Column_\($0)" },
            trees: trees.map { tree in tree.nodes.map { node in
                .init(id: node.nodeID, value: node.leafValue, feature: node.featureIndex, threshold: node.threshold,
                      missing: node.missingType, defaultLeft: node.defaultLeft, left: node.leftChild, right: node.rightChild)
            } })
        let data = try JSONEncoder().encode(payload(identity: identity, schemaID: schemaID, names: names, booster: booster))
        return try Self(data: data, expectedSHA256: SHA256Digest.hex(data), schemaID: schemaID, names: names)
    }
}
