import Foundation

/// Trusted synthetic numerical specification (aegis.graph_numerical_dependencies.v1).
/// Produced independently by scripts/generate_graph_binding_fixture.py and
/// verified against its own receipt; never derived from the graph being checked.
public struct GraphNumericalDependencies: Codable, Sendable {
    public static let specificationVersion = "aegis.graph_numerical_dependencies.v1"

    public struct ResidualStatistics: Codable, Sendable {
        public let horizonMinutes: Int
        public let residualDependencyID: String
        public let imputer: [Double]
        public let mean: [Double]
        public let scale: [Double]
        public let coefficients: [Double]
        public let intercept: Double
    }

    public let version: String
    public let manifestID: String
    public let graphID: String
    public let generation: String
    public let contractSHA256: String
    public let horizons: [Int]
    public let keepIndices: [Int]
    public let componentWeights: [[Double]]
    public let residuals: [ResidualStatistics]
}

/// Strictly verified research execution. The only way to obtain a value is
/// `verify`, which requires successful artifact binding and numerical
/// dependency binding; an unverified or unsuccessfully verified graph cannot be
/// scored through this interface. `NativeExtendedResearchGraph.predict` remains
/// the legacy unbound path kept for historical reproducibility.
public struct VerifiedResearchGraph: Sendable {
    public let graphID: String
    public let manifestID: String
    public let generation: String
    public let contractSHA256: String
    public let dependencySHA256: String
    private let graph: NativeExtendedResearchGraph

    private init(graph: NativeExtendedResearchGraph, contract: GraphBindingContract,
                 contractSHA256: String, dependencySHA256: String) {
        self.graph = graph
        self.graphID = contract.graphID
        self.manifestID = contract.manifestID
        self.generation = contract.generation
        self.contractSHA256 = contractSHA256
        self.dependencySHA256 = dependencySHA256
    }

    public static func verify(_ graph: NativeExtendedResearchGraph,
                              contractData: Data, contractReceipt: String,
                              dependencyData: Data, dependencyReceipt: String,
                              expectedGraphID: String, expectedGeneration: String) throws -> VerifiedResearchGraph {
        try graph.verifyBinding(contractData: contractData, expectedGraphID: expectedGraphID,
                                expectedManifestSHA256: contractReceipt)
        guard let contract = try? JSONDecoder().decode(GraphBindingContract.self, from: contractData) else {
            throw GraphBindingError.contractShape("decode")
        }
        guard contract.generation == expectedGeneration else {
            throw GraphBindingError.dependencyIdentityMismatch("generation")
        }
        guard SHA256Digest.hex(dependencyData) == dependencyReceipt else {
            throw GraphBindingError.dependencyReceiptMismatch
        }
        guard let dependencies = try? JSONDecoder().decode(GraphNumericalDependencies.self, from: dependencyData),
              dependencies.version == GraphNumericalDependencies.specificationVersion else {
            throw GraphBindingError.contractShape("dependency_decode")
        }
        guard dependencies.manifestID == contract.manifestID else { throw GraphBindingError.dependencyIdentityMismatch("manifestID") }
        guard dependencies.graphID == contract.graphID else { throw GraphBindingError.dependencyIdentityMismatch("graphID") }
        guard dependencies.generation == contract.generation else { throw GraphBindingError.dependencyIdentityMismatch("generation") }
        guard dependencies.contractSHA256 == contractReceipt else { throw GraphBindingError.dependencyIdentityMismatch("contractSHA256") }
        try graph.verifyNumericalDependencies(dependencies)
        return VerifiedResearchGraph(graph: graph, contract: contract, contractSHA256: contractReceipt,
                                     dependencySHA256: dependencyReceipt)
    }

    public var schema: ResearchFeatureSchema { graph.schema }

    public func predict(_ prepared: MaskedResearchInput) throws -> NativeExtendedResearchGraph.Components {
        try graph.predict(prepared)
    }

    public func predict(names: [String], rows: [[Double?]]) throws -> NativeExtendedResearchGraph.Components {
        try graph.predict(names: names, rows: rows)
    }
}

extension NativeExtendedResearchGraph {
    /// Exact comparison of every numerical dependency with the trusted specification.
    func verifyNumericalDependencies(_ spec: GraphNumericalDependencies) throws {
        guard spec.horizons == Self.horizons else { throw GraphBindingError.contractShape("dependency_horizons") }
        guard spec.keepIndices == keep else { throw GraphBindingError.projectionMismatch }
        guard spec.componentWeights.count == weights.count else { throw GraphBindingError.contractShape("component_weights") }
        for (index, horizon) in Self.horizons.enumerated() where spec.componentWeights[index] != weights[index] {
            throw GraphBindingError.componentWeightMismatch(horizon: horizon)
        }
        var byHorizon: [Int: GraphNumericalDependencies.ResidualStatistics] = [:]
        for entry in spec.residuals {
            guard byHorizon.updateValue(entry, forKey: entry.horizonMinutes) == nil else {
                throw GraphBindingError.duplicateBinding(role: "residual_statistics", horizon: entry.horizonMinutes)
            }
        }
        guard Set(byHorizon.keys).isSubset(of: Set(Self.horizons)) else { throw GraphBindingError.contractShape("unknown_horizon") }
        for (index, horizon) in Self.horizons.enumerated() {
            switch (residual[index], byHorizon[horizon]) {
            case (.none, .none):
                continue
            case (.some, .none):
                throw GraphBindingError.missingDependency(horizon: horizon)
            case (.none, .some):
                throw GraphBindingError.unexpectedArtifact(role: "residual_statistics", horizon: horizon)
            case let (.some(loaded), .some(expected)):
                guard loaded.dependencyID == expected.residualDependencyID else {
                    throw GraphBindingError.residualDependencyMismatch(horizon: horizon)
                }
                let fields: [(String, [Double], [Double])] = [
                    ("imputer", loaded.imputer, expected.imputer),
                    ("mean", loaded.mean, expected.mean),
                    ("scale", loaded.scale, expected.scale),
                    ("coefficients", loaded.coefficients, expected.coefficients),
                    ("intercept", [loaded.intercept], [expected.intercept]),
                ]
                for (name, actual, trusted) in fields where actual != trusted {
                    throw GraphBindingError.residualStatisticsMismatch(field: name, horizon: horizon)
                }
            }
        }
    }
}
