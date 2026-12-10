import Foundation

public struct NativeExtendedResearchGraph: Sendable {
    public static let horizons = Array(stride(from: 5, through: 240, by: 5))

    public struct Residual: Sendable {
        public let booster: CompiledLightweightModel
        public let imputer: [Double]
        public let mean: [Double]
        public let scale: [Double]
        public let coefficients: [Double]
        public let intercept: Double

        public init(booster: CompiledLightweightModel, imputer: [Double], mean: [Double], scale: [Double],
                    coefficients: [Double], intercept: Double) throws {
            let width = booster.artifact.featureNames.count
            guard [imputer, mean, scale, coefficients].allSatisfy({ $0.count == width && $0.allSatisfy(\.isFinite) }),
                  scale.allSatisfy({ $0 > 0 }), intercept.isFinite else { throw NativeResearchContractError.graphShape }
            self.booster = booster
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
            return dot + intercept + (try booster.rawResearchBooster(raw))
        }
    }

    public struct Components: Sendable {
        public let independent: [[Double?]]
        public let conditioned: [[Double?]]
        public let residual: [[Double?]]
        public let ensemble: [[Double?]]
    }

    public let schema: ResearchFeatureSchema
    private let independent: [CompiledLightweightModel?]
    private let conditioned: CompiledLightweightModel?
    private let residual: [Residual?]
    private let keep: [Int]
    private let weights: [[Double]]

    public init(schema: ResearchFeatureSchema, independent: [CompiledLightweightModel?],
                conditioned: CompiledLightweightModel?, residual: [Residual?], keep: [Bool], weights: [[Double]]) throws {
        let names = schema.names
        let indices = keep.indices.filter { keep[$0] }
        guard names.count == 72, keep.count == names.count, !indices.isEmpty,
              independent.count == 48, residual.count == 48, weights.count == 48,
              weights.allSatisfy({ $0.count == 3 && $0.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 } &&
                  abs($0.reduce(0, +) - 1) <= 1e-12 }),
              independent.compactMap({ $0 }).allSatisfy({ $0.artifact.featureNames == names }),
              conditioned.map({ $0.artifact.featureNames == names + ["horizon_minutes"] }) ?? true,
              residual.compactMap({ $0 }).allSatisfy({ $0.booster.artifact.featureNames == indices.map { names[$0] } }) else {
            throw NativeResearchContractError.graphShape
        }
        self.schema = schema
        self.independent = independent
        self.conditioned = conditioned
        self.residual = residual
        self.keep = indices
        self.weights = weights
    }

    public func predict(names: [String], rows: [[Double?]]) throws -> Components {
        let input = try rows.map { try schema.validate(names: names, values: $0) }
        var direct: [[Double?]] = []
        var byHorizon: [[Double?]] = []
        var statistical: [[Double?]] = []
        for row in input {
            let floatRow = row.map { $0.map { Double(Float($0)) } }
            let view = keep.map { row[$0] }
            direct.append(try independent.map { try $0?.rawResearchBooster(floatRow) })
            byHorizon.append(try Self.horizons.map { try conditioned?.rawResearchBooster(floatRow + [Double($0)]) })
            statistical.append(try residual.map { try $0?.predict(view) })
        }
        var ensemble = Array(repeating: [Double?](repeating: nil, count: 48), count: rows.count)
        for step in Self.horizons.indices {
            let cells = rows.indices.map { [direct[$0][step], byHorizon[$0][step], statistical[$0][step]] }
            // Python _predict_ensemble abstains for the whole batch at that horizon.
            guard cells.allSatisfy({ $0.allSatisfy { $0?.isFinite == true } }) else { continue }
            for index in rows.indices {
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
