#if !os(macOS)
#error("DesktopExecutionCandidate is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import CoreML
import Foundation

public enum NativeExecutionError: Error, Sendable, Equatable {
    case invalidInputShape(String)
    case missingModelInput(String)
    case missingModelOutput(String)
    case invalidTreeTopology(String)
    case nonfiniteValue(String)
}

/// Genuine Core ML FP32 cpuOnly executor for `lstm_typed_step_v1` ([1, 288, 38] -> [1, 48, 3]).
public enum CoreMLLSTMExecutor {
    public static func canonicalConfiguration() -> MLModelConfiguration {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly
        return cfg
    }

    public static func executeFP32(
        mlpackageURL: URL,
        inputs: [[[Double]]]
    ) throws -> (point48: [[Double]], allQuantiles: [[[Double]]], computePolicy: String) {
        let cfg = canonicalConfiguration()
        let compiledURL = try MLModel.compileModel(at: mlpackageURL)
        defer { try? FileManager.default.removeItem(at: compiledURL) }
        let model = try MLModel(contentsOf: compiledURL, configuration: cfg)

        let inputName = model.modelDescription.inputDescriptionsByName.keys.sorted().first ?? "x"
        let outputName = model.modelDescription.outputDescriptionsByName.keys.sorted().first ?? "var_102"

        var pointRows: [[Double]] = []
        var quantileRows: [[[Double]]] = []

        for originWindow in inputs {
            guard originWindow.count == 288, originWindow.allSatisfy({ $0.count == 38 }) else {
                throw NativeExecutionError.invalidInputShape("Expected [288, 38] window for contextual LSTM")
            }
            let mlArray = try MLMultiArray(shape: [1, 288, 38], dataType: .float32)
            let ptr = mlArray.dataPointer.bindMemory(to: Float32.self, capacity: 288 * 38)
            var idx = 0
            for t in 0..<288 {
                for c in 0..<38 {
                    let v = originWindow[t][c]
                    guard v.isFinite else {
                        throw NativeExecutionError.nonfiniteValue("Nonfinite LSTM input at (\(t), \(c))")
                    }
                    ptr[idx] = Float32(v)
                    idx += 1
                }
            }
            let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: mlArray])
            let prediction = try model.prediction(from: provider)
            guard let outFeature = prediction.featureValue(for: outputName)?.multiArrayValue else {
                throw NativeExecutionError.missingModelOutput("Missing Core ML output feature \(outputName)")
            }
            guard outFeature.shape.map({ $0.intValue }) == [1, 48, 3] else {
                throw NativeExecutionError.invalidInputShape("Unexpected LSTM output shape: \(outFeature.shape)")
            }

            var pts: [Double] = []
            var qs: [[Double]] = []
            pts.reserveCapacity(48)
            qs.reserveCapacity(48)
            for h in 0..<48 {
                let q0 = outFeature[[0, NSNumber(value: h), 0]].doubleValue
                let q1 = outFeature[[0, NSNumber(value: h), 1]].doubleValue
                let q2 = outFeature[[0, NSNumber(value: h), 2]].doubleValue
                guard q0.isFinite, q1.isFinite, q2.isFinite else {
                    throw NativeExecutionError.nonfiniteValue("Nonfinite Core ML output at step \(h)")
                }
                pts.append(q1)
                qs.append([q0, q1, q2])
            }
            pointRows.append(pts)
            quantileRows.append(qs)
        }
        return (pointRows, quantileRows, "cpuOnly_fp32")
    }
}

public struct NativeTreeNode: Codable, Sendable, Equatable {
    public let featureIndex: Int?
    public let threshold: Double?
    public let defaultLeft: Bool?
    public let leftChild: Int?
    public let rightChild: Int?
    public let leafValue: Double?

    public init(
        featureIndex: Int? = nil,
        threshold: Double? = nil,
        defaultLeft: Bool? = nil,
        leftChild: Int? = nil,
        rightChild: Int? = nil,
        leafValue: Double? = nil
    ) {
        self.featureIndex = featureIndex
        self.threshold = threshold
        self.defaultLeft = defaultLeft
        self.leftChild = leftChild
        self.rightChild = rightChild
        self.leafValue = leafValue
    }
}

public struct NativeLightGBMArtifact: Codable, Sendable, Equatable {
    public let componentID: String
    public let featureOrder: [String]
    public let horizons: [Int]
    /// `[horizonIndex][treeIndex][nodeIndex]`
    public let horizonTrees: [[[NativeTreeNode]]]

    public init(
        componentID: String,
        featureOrder: [String],
        horizons: [Int],
        horizonTrees: [[[NativeTreeNode]]]
    ) {
        self.componentID = componentID
        self.featureOrder = featureOrder
        self.horizons = horizons
        self.horizonTrees = horizonTrees
    }
}

/// Genuine LightGBM tree-traversal scorer (Float32 inputs, Float64 accumulation).
public enum NativeLightGBMScorer {
    public static func scoreTree(_ nodes: [NativeTreeNode], features: [Double?]) throws -> Double {
        guard !nodes.isEmpty else {
            throw NativeExecutionError.invalidTreeTopology("Empty LightGBM tree")
        }
        var idx = 0
        var steps = 0
        while steps < nodes.count {
            let node = nodes[idx]
            if let leaf = node.leafValue {
                guard leaf.isFinite else {
                    throw NativeExecutionError.nonfiniteValue("Nonfinite LightGBM leaf value")
                }
                return leaf
            }
            guard let fIdx = node.featureIndex,
                  let thresh = node.threshold,
                  let left = node.leftChild,
                  let right = node.rightChild,
                  fIdx >= 0, fIdx < features.count,
                  left >= 0, left < nodes.count,
                  right >= 0, right < nodes.count else {
                throw NativeExecutionError.invalidTreeTopology("Malformed LightGBM split node at \(idx)")
            }
            let goLeft: Bool
            if let raw = features[fIdx], raw.isFinite {
                goLeft = Double(Float32(raw)) <= thresh
            } else {
                goLeft = node.defaultLeft ?? true
            }
            idx = goLeft ? left : right
            steps += 1
        }
        throw NativeExecutionError.invalidTreeTopology("Cycle detected in LightGBM tree")
    }

    public static func execute(
        artifactURL: URL,
        inputs: [[Double?]],
        expectedFeatureOrder: [String],
        expectedHorizons: [Int]
    ) throws -> [[Double]] {
        let data = try Data(contentsOf: artifactURL)
        let artifact = try JSONDecoder().decode(NativeLightGBMArtifact.self, from: data)
        guard artifact.featureOrder == expectedFeatureOrder else {
            throw NativeExecutionError.invalidInputShape("LightGBM feature order mismatch")
        }
        guard artifact.horizons == expectedHorizons,
              artifact.horizonTrees.count == expectedHorizons.count else {
            throw NativeExecutionError.invalidInputShape("LightGBM horizon count mismatch")
        }

        var results: [[Double]] = []
        results.reserveCapacity(inputs.count)
        for row in inputs {
            guard row.count == expectedFeatureOrder.count else {
                throw NativeExecutionError.invalidInputShape("Feature row length mismatch")
            }
            var horizonVals: [Double] = []
            horizonVals.reserveCapacity(expectedHorizons.count)
            for trees in artifact.horizonTrees {
                var sum = 0.0
                for tree in trees {
                    sum += try scoreTree(tree, features: row)
                }
                horizonVals.append(sum)
            }
            results.append(horizonVals)
        }
        return results
    }
}

/// Genuine native math for parent blend, 50/50 extended ensemble, calibration, and Method C.
public enum NativePortfolioCombiner {
    public static func parentBlend(broad: [[Double]], recent: [[Double]], weights: [Double]) throws -> [[Double]] {
        guard broad.count == recent.count else {
            throw NativeExecutionError.invalidInputShape("Origin count mismatch in parentBlend")
        }
        return try zip(broad, recent).map { bRow, rRow in
            guard bRow.count == weights.count, rRow.count == weights.count else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in parentBlend")
            }
            return zip(zip(bRow, rRow), weights).map { pair, w in
                w * pair.0 + (1.0 - w) * pair.1
            }
        }
    }

    public static func extendedEnsemble5050(parent: [[Double]], lstm: [[Double]]) throws -> [[Double]] {
        guard parent.count == lstm.count else {
            throw NativeExecutionError.invalidInputShape("Origin count mismatch in extendedEnsemble5050")
        }
        return try zip(parent, lstm).map { pRow, lRow in
            guard pRow.count == lRow.count else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in extendedEnsemble5050")
            }
            return zip(pRow, lRow).map { 0.5 * $0 + 0.5 * $1 }
        }
    }

    public static func applyCalibration(raw: [[Double]], offsets: [Double]) throws -> [[Double]] {
        try raw.map { row in
            guard row.count == offsets.count else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in applyCalibration")
            }
            return zip(row, offsets).map(+)
        }
    }

    public static func methodCHalfWidth(
        lgbm: [[Double]],
        lstm: [[Double]],
        intercepts: [Double],
        slopes: [Double],
        multipliers: [Double]
    ) throws -> [[Double]] {
        guard lgbm.count == lstm.count else {
            throw NativeExecutionError.invalidInputShape("Origin count mismatch in methodCHalfWidth")
        }
        return try zip(lgbm, lstm).map { gRow, lRow in
            guard gRow.count == intercepts.count,
                  lRow.count == intercepts.count,
                  slopes.count == intercepts.count,
                  multipliers.count == intercepts.count else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in methodCHalfWidth")
            }
            return (0..<intercepts.count).map { h in
                let errHat = intercepts[h] + slopes[h] * abs(gRow[h] - lRow[h])
                return multipliers[h] * errHat
            }
        }
    }
}
