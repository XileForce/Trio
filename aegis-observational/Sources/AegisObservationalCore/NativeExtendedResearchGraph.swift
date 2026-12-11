import Foundation

public struct NativeExtendedResearchGraph: Sendable {
    public static let horizons = Array(stride(from: 5, through: 240, by: 5))

    enum Booster: Sendable {
        case legacy(CompiledLightweightModel)
        case point(CompiledResearchPoint)

        func matches(_ schema: ResearchFeatureSchema, names: [String]) -> Bool {
            switch self {
            case let .legacy(model): model.artifact.featureNames == names
            case let .point(model): model.schemaID == schema.identity && model.names == names
            }
        }

        func score(_ values: [Double?]) throws -> Double {
            switch self {
            case let .legacy(model): try model.rawResearchBooster(values)
            case let .point(model): try model.scorePreparedFloat32(values)
            }
        }
    }

    public struct Residual: Sendable {
        let booster: Booster
        /// Identity of the statistical dependency this residual booster is bound to.
        /// Nil only for legacy synthetic fixtures that predate binding contracts;
        /// strict graph binding verification rejects unbound residuals.
        public let dependencyID: String?
        public let imputer: [Double]
        public let mean: [Double]
        public let scale: [Double]
        public let coefficients: [Double]
        public let intercept: Double

        public init(booster: CompiledLightweightModel, imputer: [Double], mean: [Double], scale: [Double],
                    coefficients: [Double], intercept: Double, dependencyID: String? = nil) throws {
            try self.init(booster: .legacy(booster), width: booster.artifact.featureNames.count,
                          imputer: imputer, mean: mean, scale: scale, coefficients: coefficients, intercept: intercept,
                          dependencyID: dependencyID)
        }

        public init(point: CompiledResearchPoint, imputer: [Double], mean: [Double], scale: [Double],
                    coefficients: [Double], intercept: Double, dependencyID: String? = nil) throws {
            try self.init(booster: .point(point), width: point.names.count, imputer: imputer, mean: mean,
                          scale: scale, coefficients: coefficients, intercept: intercept, dependencyID: dependencyID)
        }

        init(booster: Booster, width: Int, imputer: [Double], mean: [Double], scale: [Double],
             coefficients: [Double], intercept: Double, dependencyID: String? = nil) throws {
            guard [imputer, mean, scale, coefficients].allSatisfy({ $0.count == width && $0.allSatisfy(\.isFinite) }),
                  scale.allSatisfy({ $0 > 0 }), intercept.isFinite else { throw NativeResearchContractError.graphShape }
            self.booster = booster
            self.dependencyID = dependencyID
            self.imputer = imputer
            self.mean = mean
            self.scale = scale
            self.coefficients = coefficients
            self.intercept = intercept
        }

        func predict(_ features: [Double?]) throws -> Double {
            let dot = features.indices.reduce(0.0) { total, index in
                total + ((features[index] ?? imputer[index]) - mean[index]) / scale[index] * coefficients[index]
            }
            let raw = features.map { $0.map { Double(Float($0)) } }
            return dot + intercept + (try booster.score(raw))
        }
    }

    public struct Components: Sendable {
        public let independent: [[Double?]]
        public let conditioned: [[Double?]]
        public let residual: [[Double?]]
        public let ensemble: [[Double?]]
    }

    public let schema: ResearchFeatureSchema
    let independent: [Booster?]
    let conditioned: Booster?
    let residual: [Residual?]
    private let keep: [Int]
    private let weights: [[Double]]

    public init(schema: ResearchFeatureSchema, independent: [CompiledLightweightModel?],
                conditioned: CompiledLightweightModel?, residual: [Residual?], keep: [Bool], weights: [[Double]]) throws {
        try self.init(schema: schema, boosters: independent.map { $0.map(Booster.legacy) },
                      conditioned: conditioned.map(Booster.legacy), residual: residual, keep: keep, weights: weights)
    }

    public init(schema: ResearchFeatureSchema, pointIndependent: [CompiledResearchPoint?],
                conditioned: CompiledResearchPoint?, residual: [Residual?], keep: [Bool], weights: [[Double]]) throws {
        try self.init(schema: schema, boosters: pointIndependent.map { $0.map(Booster.point) },
                      conditioned: conditioned.map(Booster.point), residual: residual, keep: keep, weights: weights)
    }

    init(schema: ResearchFeatureSchema, boosters: [Booster?], conditioned: Booster?,
         residual: [Residual?], keep: [Bool], weights: [[Double]]) throws {
        let names = schema.names
        let indices = keep.indices.filter { keep[$0] }
        guard names.count == 72, keep.count == names.count, !indices.isEmpty,
              boosters.count == 48, residual.count == 48, weights.count == 48,
              weights.allSatisfy({ $0.count == 3 && $0.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 } &&
                  abs($0.reduce(0, +) - 1) <= 1e-12 }),
              boosters.compactMap({ $0 }).allSatisfy({ $0.matches(schema, names: names) }),
              conditioned.map({ $0.matches(schema, names: names + ["horizon_minutes"]) }) ?? true,
              residual.compactMap({ $0 }).allSatisfy({ $0.booster.matches(schema, names: indices.map { names[$0] }) }) else {
            throw NativeResearchContractError.graphShape
        }
        self.schema = schema
        self.independent = boosters
        self.conditioned = conditioned
        self.residual = residual
        self.keep = indices
        self.weights = weights
    }

    public func predict(names: [String], rows: [[Double?]]) throws -> Components {
        try predict(MaskedResearchInput(schema: schema, names: names, unmaskedRows: rows))
    }

    public func predict(_ prepared: MaskedResearchInput) throws -> Components {
        guard prepared.schema == schema else { throw NativeResearchContractError.featureSchema }
        let input = prepared.rows
        var direct: [[Double?]] = []
        var byHorizon: [[Double?]] = []
        var statistical: [[Double?]] = []
        for row in input {
            let floatRow = row.map { $0.map { Double(Float($0)) } }
            let view = keep.map { row[$0] }
            direct.append(try independent.map { try $0?.score(floatRow) })
            byHorizon.append(try Self.horizons.map { try conditioned?.score(floatRow + [Double($0)]) })
            statistical.append(try residual.map { try $0?.predict(view) })
        }
        var ensemble = Array(repeating: [Double?](repeating: nil, count: 48), count: input.count)
        for step in Self.horizons.indices {
            let cells = input.indices.map { [direct[$0][step], byHorizon[$0][step], statistical[$0][step]] }
            // Python _predict_ensemble abstains for the whole batch at that horizon.
            guard cells.allSatisfy({ $0.allSatisfy { $0?.isFinite == true } }) else { continue }
            for index in input.indices {
                let value = zip(cells[index].compactMap { $0 }, weights[step]).reduce(0.0) { $0 + $1.0 * $1.1 }
                ensemble[index][step] = value.isFinite ? value : nil
            }
        }
        return Components(independent: direct, conditioned: byHorizon, residual: statistical, ensemble: ensemble)
    }
}

public enum ResearchComposition {
    public struct Calibration: Sendable {
        public let point: [Double?]
        public let low: [Double?]
        public let high: [Double?]
    }

    public static func parent(broad: [Double?], recent: [Double?], weights: [[Double]]) throws -> [Double?] {
        guard broad.count == 48, recent.count == 48, weights.count == 48,
              weights.allSatisfy({ $0.count == 2 && $0.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 } &&
                  abs($0[0] + $0[1] - 1) <= 1e-12 }) else { throw NativeResearchContractError.arithmeticShape }
        return weights.indices.map { mix(broad[$0], recent[$0], weight: weights[$0]) }
    }

    public static func equal(parent: [Double?], contextual: [Double?]) throws -> [Double?] {
        guard parent.count == 48, contextual.count == 48 else { throw NativeResearchContractError.arithmeticShape }
        return zip(parent, contextual).map { mix($0, $1, weight: [0.5, 0.5]) }
    }

    public static func calibrated(_ point: [Double?], offsets: [Double?], pads: [Double?]) throws -> Calibration {
        guard point.count == 48, offsets.count == 48, pads.count == 48,
              offsets.compactMap({ $0 }).allSatisfy(\.isFinite),
              pads.compactMap({ $0 }).allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw NativeResearchContractError.arithmeticShape
        }
        let center = zip(point, offsets).map { mix($0, $1, weight: [1, 1]) }
        let low = zip(center, pads).map { mix($0, $1, weight: [1, -1]) }
        let high = zip(center, pads).map { mix($0, $1, weight: [1, 1]) }
        return Calibration(point: center, low: low, high: high)
    }

    private static func mix(_ a: Double?, _ b: Double?, weight: [Double]) -> Double? {
        guard let a, let b, a.isFinite, b.isFinite else { return nil }
        let value = weight[0] * a + weight[1] * b
        return value.isFinite ? value : nil
    }
}
