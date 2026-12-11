import Foundation

/// Versioned synthetic binding contract (aegis.graph_binding.v1).
///
/// The contract declares, for one graph generation, which artifact identity
/// and SHA-256 must occupy every component role and horizon. Expected values
/// are supplied by an independently generated trusted manifest (see
/// scripts/generate_graph_binding_fixture.py); they are never derived from
/// the artifact being checked. The trusted manifest receipt is verified
/// separately before the contract is used.
public struct GraphBindingContract: Codable, Sendable {
    public static let contractVersion = "aegis.graph_binding.v1"

    public enum Role: String, Codable, Sendable {
        case independent
        case conditioned
        case residual
    }

    public struct Component: Codable, Sendable {
        public let role: Role
        /// Required for independent and residual; nil for the multi-horizon conditioned model.
        public let horizonMinutes: Int?
        public let artifactID: String
        public let artifactSHA256: String
        public let schemaID: String
        /// Required for residual components; identifies the statistical dependency.
        public let residualDependencyID: String?
    }

    public let version: String
    public let manifestID: String
    public let graphID: String
    public let generation: String
    public let schemaID: String
    public let components: [Component]
}

public enum GraphBindingError: Error, Equatable, Sendable {
    case contractShape(String)
    case manifestReceiptMismatch
    case graphSubstitution(expected: String, actual: String)
    case schemaMismatch(expected: String, actual: String)
    case artifactMismatch(role: String, horizon: Int)
    case artifactIdentityMismatch(role: String, horizon: Int)
    case residualDependencyMismatch(horizon: Int)
    case missingBinding(role: String, horizon: Int)
    case unexpectedArtifact(role: String, horizon: Int)
    case unboundLegacyArtifact(role: String, horizon: Int)
    case duplicateBinding(role: String, horizon: Int)
    case dependencyReceiptMismatch
    case dependencyIdentityMismatch(String)
    case projectionMismatch
    case componentWeightMismatch(horizon: Int)
    case residualStatisticsMismatch(field: String, horizon: Int)
    case missingDependency(horizon: Int)
}

extension NativeExtendedResearchGraph.Booster {
    /// Artifact identity for strict binding verification.
    /// Legacy boosters predate the point-only artifact contract and cannot be
    /// bound through the strict interface.
    var bindingIdentity: (artifactID: String, sha256: String, schemaID: String)? {
        switch self {
        case .legacy: return nil
        case let .point(model): return (model.artifactID, model.sha256, model.schemaID)
        }
    }
}

extension NativeExtendedResearchGraph {
    /// Verifies this graph against an independently supplied trusted binding
    /// contract. `expectedGraphID` is the caller's own declaration of which
    /// graph role it is loading (for example broad versus recent), which
    /// prevents substitution of one graph for another.
    /// `expectedManifestSHA256` is the trusted receipt for the exact contract
    /// bytes, supplied independently of the contract itself.
    public func verifyBinding(contractData: Data, expectedGraphID: String, expectedManifestSHA256: String) throws {
        guard SHA256Digest.hex(contractData) == expectedManifestSHA256 else {
            throw GraphBindingError.manifestReceiptMismatch
        }
        guard let contract = try? JSONDecoder().decode(GraphBindingContract.self, from: contractData),
              contract.version == GraphBindingContract.contractVersion,
              !contract.graphID.isEmpty, !contract.generation.isEmpty, !contract.manifestID.isEmpty,
              !contract.components.isEmpty else {
            throw GraphBindingError.contractShape("decode")
        }
        guard contract.graphID == expectedGraphID else {
            throw GraphBindingError.graphSubstitution(expected: expectedGraphID, actual: contract.graphID)
        }
        guard contract.schemaID == schema.identity else {
            throw GraphBindingError.schemaMismatch(expected: contract.schemaID, actual: schema.identity)
        }
        var seen = Set<String>()
        for component in contract.components {
            let key = "\(component.role.rawValue):\(component.horizonMinutes ?? -1)"
            guard seen.insert(key).inserted else {
                throw GraphBindingError.duplicateBinding(role: component.role.rawValue, horizon: component.horizonMinutes ?? -1)
            }
            guard component.schemaID == schema.identity else {
                throw GraphBindingError.schemaMismatch(expected: component.schemaID, actual: schema.identity)
            }
            switch component.role {
            case .independent, .residual:
                guard let horizon = component.horizonMinutes, Self.horizons.contains(horizon) else {
                    throw GraphBindingError.contractShape("horizon")
                }
            case .conditioned:
                guard component.horizonMinutes == nil else { throw GraphBindingError.contractShape("conditioned_horizon") }
            }
        }

        func verify(booster: NativeExtendedResearchGraph.Booster?, binding: GraphBindingContract.Component?,
                    role: String, horizon: Int) throws {
            switch (booster, binding) {
            case (.none, .some):
                throw GraphBindingError.missingBinding(role: role, horizon: horizon)
            case (.some, .none):
                throw GraphBindingError.unexpectedArtifact(role: role, horizon: horizon)
            case (.none, .none):
                return
            case let (.some(loaded), .some(expected)):
                guard let identity = loaded.bindingIdentity else {
                    throw GraphBindingError.unboundLegacyArtifact(role: role, horizon: horizon)
                }
                guard identity.schemaID == expected.schemaID else {
                    throw GraphBindingError.schemaMismatch(expected: expected.schemaID, actual: identity.schemaID)
                }
                guard identity.artifactID == expected.artifactID else {
                    throw GraphBindingError.artifactIdentityMismatch(role: role, horizon: horizon)
                }
                guard identity.sha256 == expected.artifactSHA256 else {
                    throw GraphBindingError.artifactMismatch(role: role, horizon: horizon)
                }
            }
        }

        func binding(for role: GraphBindingContract.Role, horizon: Int?) -> GraphBindingContract.Component? {
            contract.components.first { $0.role == role && $0.horizonMinutes == horizon }
        }

        for (index, horizon) in Self.horizons.enumerated() {
            try verify(booster: independentBoosters[index], binding: binding(for: .independent, horizon: horizon),
                       role: "independent", horizon: horizon)
            let residualBinding = binding(for: .residual, horizon: horizon)
            try verify(booster: residualBoosters[index]?.booster, binding: residualBinding,
                       role: "residual", horizon: horizon)
            if case let (.some(residual), .some(expected)) = (residualBoosters[index], residualBinding) {
                guard let expectedDependency = expected.residualDependencyID, !expectedDependency.isEmpty else {
                    throw GraphBindingError.contractShape("residual_dependency")
                }
                guard residual.dependencyID == expectedDependency else {
                    throw GraphBindingError.residualDependencyMismatch(horizon: horizon)
                }
            }
        }
        try verify(booster: conditionedBooster, binding: binding(for: .conditioned, horizon: nil),
                   role: "conditioned", horizon: -1)
        // Reject contract bindings for roles/horizons this graph does not even model.
        let declaredHorizons = Set(contract.components.compactMap(\.horizonMinutes))
        guard declaredHorizons.isSubset(of: Set(Self.horizons)) else {
            throw GraphBindingError.contractShape("unknown_horizon")
        }
    }

    // Accessors kept internal: binding verification must not widen the public research surface.
    var independentBoosters: [NativeExtendedResearchGraph.Booster?] { independent }
    var conditionedBooster: NativeExtendedResearchGraph.Booster? { conditioned }
    var residualBoosters: [NativeExtendedResearchGraph.Residual?] { residual }
}
