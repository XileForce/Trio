#if !os(macOS)
#error("AegisOfflineParity is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import Foundation

public enum ParityStatus: String, Codable, Sendable, Equatable {
    case verificationNotExecuted = "VERIFICATION_NOT_EXECUTED"
    case artifactIdentityMismatch = "ARTIFACT_IDENTITY_MISMATCH"
    case referenceUnavailable = "REFERENCE_UNAVAILABLE"
    case inputContractMismatch = "INPUT_CONTRACT_MISMATCH"
    case outputShapeMismatch = "OUTPUT_SHAPE_MISMATCH"
    case missingnessMaskMismatch = "MISSINGNESS_MASK_MISMATCH"
    case nonfiniteOutput = "NONFINITE_OUTPUT"
    case numericalParityFail = "NUMERICAL_PARITY_FAIL"
    case numericalParityPass = "NUMERICAL_PARITY_PASS"
}

public struct ComponentSpec: Codable, Sendable, Equatable {
    public let componentID: String
    public let role: String
    public let artifactID: String
    public let artifactSHA256: String
    public let dependencyID: String
    public let featureSchemaID: String
    public let featureOrder: [String]
    public let expectedInputShape: [Int]
    public let expectedOutputShape: [Int]
    public let horizons: [Int]
    public let outputChannels: [String]
    public let expectedOriginIDs: [String]
    public let maxAllowedTolerance: Double

    public init(
        componentID: String,
        role: String,
        artifactID: String,
        artifactSHA256: String,
        dependencyID: String,
        featureSchemaID: String,
        featureOrder: [String],
        expectedInputShape: [Int],
        expectedOutputShape: [Int],
        horizons: [Int],
        outputChannels: [String] = ["point"],
        expectedOriginIDs: [String],
        maxAllowedTolerance: Double = 0.001
    ) {
        self.componentID = componentID
        self.role = role
        self.artifactID = artifactID
        self.artifactSHA256 = artifactSHA256
        self.dependencyID = dependencyID
        self.featureSchemaID = featureSchemaID
        self.featureOrder = featureOrder
        self.expectedInputShape = expectedInputShape
        self.expectedOutputShape = expectedOutputShape
        self.horizons = horizons
        self.outputChannels = outputChannels
        self.expectedOriginIDs = expectedOriginIDs
        self.maxAllowedTolerance = maxAllowedTolerance
    }
}

public struct ParityInputContract: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = "aegis.offline_parity_input.v2"
    public static let canonicalMaxTolerance = 0.001
    /// Until independent review authorizes a private execution workflow,
    /// `"authorized_private_offline"` is rejected and only synthetic acceptance
    /// or clearly labeled untrusted array comparison is permitted.
    public static let approvedClassifications: Set<String> = [
        "synthetic_fixture",
        "untrusted_array_comparison",
    ]

    public let verificationSchemaVersion: String
    public let evidenceClassification: String
    public let referenceProvenance: String
    public let precision: String
    public let defaultTolerance: Double
    public let componentTolerances: [String: Double]
    public let expectedComponents: [ComponentSpec]

    public init(
        verificationSchemaVersion: String = currentSchemaVersion,
        evidenceClassification: String,
        referenceProvenance: String,
        precision: String = "fp32",
        defaultTolerance: Double = 0.001,
        componentTolerances: [String: Double] = [:],
        expectedComponents: [ComponentSpec]
    ) {
        self.verificationSchemaVersion = verificationSchemaVersion
        self.evidenceClassification = evidenceClassification
        self.referenceProvenance = referenceProvenance
        self.precision = precision
        self.defaultTolerance = defaultTolerance
        self.componentTolerances = componentTolerances
        self.expectedComponents = expectedComponents
    }
}

public struct ComponentObservation: Codable, Sendable, Equatable {
    public let componentID: String
    public let role: String
    public let artifactID: String
    public let artifactSHA256: String
    public let dependencyID: String
    public let featureSchemaID: String
    public let featureOrder: [String]
    public let inputShape: [Int]
    public let outputShape: [Int]
    public let horizons: [Int]
    public let originIDs: [String]
    public let actualValues: [[Double]]
    public let actualMask: [[Bool]]
    public let referenceValues: [[Double]]
    public let referenceMask: [[Bool]]

    public init(
        componentID: String,
        role: String,
        artifactID: String,
        artifactSHA256: String,
        dependencyID: String,
        featureSchemaID: String,
        featureOrder: [String],
        inputShape: [Int],
        outputShape: [Int],
        horizons: [Int],
        originIDs: [String],
        actualValues: [[Double]],
        actualMask: [[Bool]],
        referenceValues: [[Double]],
        referenceMask: [[Bool]]
    ) {
        self.componentID = componentID
        self.role = role
        self.artifactID = artifactID
        self.artifactSHA256 = artifactSHA256
        self.dependencyID = dependencyID
        self.featureSchemaID = featureSchemaID
        self.featureOrder = featureOrder
        self.inputShape = inputShape
        self.outputShape = outputShape
        self.horizons = horizons
        self.originIDs = originIDs
        self.actualValues = actualValues
        self.actualMask = actualMask
        self.referenceValues = referenceValues
        self.referenceMask = referenceMask
    }
}

public struct ParityRequest: Codable, Sendable, Equatable {
    public let contract: ParityInputContract
    public let executed: Bool
    public let observations: [ComponentObservation]

    public init(contract: ParityInputContract, executed: Bool = true, observations: [ComponentObservation]) {
        self.contract = contract
        self.executed = executed
        self.observations = observations
    }
}

public struct HorizonErrorSummary: Codable, Sendable, Equatable {
    public let horizonMinutes: Int
    public let cellCount: Int
    public let maxAbsError: Double?
    public let meanAbsError: Double?
    public let rmse: Double?
}

public struct ComponentErrorSummary: Codable, Sendable, Equatable {
    public let componentID: String
    public let role: String
    public let tolerance: Double
    public let cellCount: Int
    public let maxAbsError: Double?
    public let meanAbsError: Double?
    public let rmse: Double?
    public let status: ParityStatus
    public let horizonSummaries: [HorizonErrorSummary]
}

public struct OfflineParityResult: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = "aegis.offline_parity_result.v2"

    public let verificationSchemaVersion: String
    public let status: ParityStatus
    public let evidenceClassification: String
    public let referenceProvenance: String
    public let precision: String
    /// Request-supplied identity equality is not independent artifact authentication.
    public let artifactAuthenticity: String
    public let executionProvenance: String
    public let comparisonScope: String
    /// Numerical parity never establishes clinical validity or treatment safety.
    public let clinicalValidityClaimed: Bool
    public let maxAbsError: Double?
    public let meanAbsError: Double?
    public let rmse: Double?
    public let componentSummaries: [ComponentErrorSummary]
    public let reasons: [String]
}
