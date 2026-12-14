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
    case unsupportedModelStructure(String)
    case invalidParameters(String)
    case nonfiniteValue(String)
}

/// Genuine Core ML FP32 cpuOnly executor for `lstm_typed_step_v1` ([1, 288, 38] -> [1, 48, 3]).
public enum CoreMLLSTMExecutor {
    public static func canonicalConfiguration() -> MLModelConfiguration {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly
        return cfg
    }

    public struct LSTMExecutionOutput: Sendable, Equatable {
        public let point48: [[Double]]
        public let pointValidMask48: [[Bool]]
        /// Flattened [N][48 * 3] covering all 3 output channels (q05, q50, q95).
        public let allChannels144: [[Double]]
        public let allChannelsValidMask144: [[Bool]]
        public let computePolicy: String
    }

    public static func executeFP32(
        authenticatedPackageURL: URL,
        inputFeatureName: String,
        outputFeatureName: String,
        targetScale: Double = 1.0,
        targetCenter: Double = 0.0,
        inputs: [[[Double]]]
    ) throws -> LSTMExecutionOutput {
        guard targetScale.isFinite, targetScale > 0.0, targetCenter.isFinite else {
            throw NativeExecutionError.invalidParameters("Invalid LSTM targetScale or targetCenter")
        }
        let cfg = canonicalConfiguration()
        let compiledURL = try MLModel.compileModel(at: authenticatedPackageURL)
        defer { try? FileManager.default.removeItem(at: compiledURL) }
        let model = try MLModel(contentsOf: compiledURL, configuration: cfg)

        guard let inputDesc = model.modelDescription.inputDescriptionsByName[inputFeatureName],
              let inputConstraint = inputDesc.multiArrayConstraint,
              inputConstraint.shape.map({ $0.intValue }) == [1, 288, 38] else {
            throw NativeExecutionError.missingModelInput(
                "Missing or mismatched Core ML input '\(inputFeatureName)' with expected shape [1, 288, 38]"
            )
        }
        guard let outputDesc = model.modelDescription.outputDescriptionsByName[outputFeatureName],
              let outputConstraint = outputDesc.multiArrayConstraint,
              outputConstraint.shape.map({ $0.intValue }) == [1, 48, 3] else {
            throw NativeExecutionError.missingModelOutput(
                "Missing or mismatched Core ML output '\(outputFeatureName)' with expected shape [1, 48, 3]"
            )
        }

        var pointRows: [[Double]] = []
        var pointMasks: [[Bool]] = []
        var allChannelRows: [[Double]] = []
        var allChannelMasks: [[Bool]] = []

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
            let provider = try MLDictionaryFeatureProvider(dictionary: [inputFeatureName: mlArray])
            let prediction = try model.prediction(from: provider)
            guard let outFeature = prediction.featureValue(for: outputFeatureName)?.multiArrayValue else {
                throw NativeExecutionError.missingModelOutput("Missing Core ML output feature \(outputFeatureName)")
            }
            guard outFeature.shape.map({ $0.intValue }) == [1, 48, 3] else {
                throw NativeExecutionError.invalidInputShape("Unexpected LSTM output shape: \(outFeature.shape)")
            }

            var pts: [Double] = []
            var pMask: [Bool] = []
            var chVals: [Double] = []
            var chMask: [Bool] = []
            pts.reserveCapacity(48)
            pMask.reserveCapacity(48)
            chVals.reserveCapacity(144)
            chMask.reserveCapacity(144)
            for h in 0..<48 {
                let rawQ0 = outFeature[[0, NSNumber(value: h), 0]].doubleValue
                let rawQ1 = outFeature[[0, NSNumber(value: h), 1]].doubleValue
                let rawQ2 = outFeature[[0, NSNumber(value: h), 2]].doubleValue
                guard rawQ0.isFinite, rawQ1.isFinite, rawQ2.isFinite else {
                    throw NativeExecutionError.nonfiniteValue("Nonfinite Core ML output at step \(h)")
                }
                // Apply target transformation exactly once: restored = raw * scale + center
                let q0 = rawQ0 * targetScale + targetCenter
                let q1 = rawQ1 * targetScale + targetCenter
                let q2 = rawQ2 * targetScale + targetCenter
                pts.append(q1)
                pMask.append(true)
                chVals.append(contentsOf: [q0, q1, q2])
                chMask.append(contentsOf: [true, true, true])
            }
            pointRows.append(pts)
            pointMasks.append(pMask)
            allChannelRows.append(chVals)
            allChannelMasks.append(chMask)
        }
        return LSTMExecutionOutput(
            point48: pointRows,
            pointValidMask48: pointMasks,
            allChannels144: allChannelRows,
            allChannelsValidMask144: allChannelMasks,
            computePolicy: "cpuOnly_fp32"
        )
    }
}

public struct NativeTreeNode: Codable, Sendable, Equatable {
    public let featureIndex: Int?
    public let threshold: Double?
    public let defaultLeft: Bool?
    public let decisionType: String?
    public let leftChild: Int?
    public let rightChild: Int?
    public let leafValue: Double?

    public init(
        featureIndex: Int? = nil,
        threshold: Double? = nil,
        defaultLeft: Bool? = nil,
        decisionType: String? = nil,
        leftChild: Int? = nil,
        rightChild: Int? = nil,
        leafValue: Double? = nil
    ) {
        self.featureIndex = featureIndex
        self.threshold = threshold
        self.defaultLeft = defaultLeft
        self.decisionType = decisionType
        self.leftChild = leftChild
        self.rightChild = rightChild
        self.leafValue = leafValue
    }
}

public struct NativeLightGBMArtifact: Codable, Sendable, Equatable {
    public let componentID: String
    public let featureOrder: [String]
    public let horizons: [Int]
    public let baseScore: Double?
    public let learningRate: Double?
    public let missingSentinel: Double?
    public let abstentionContract: ShortHorizonAbstentionContract?
    /// `[outputSlotIndex][treeIndex][nodeIndex]`
    public let horizonTrees: [[[NativeTreeNode]]]

    public init(
        componentID: String,
        featureOrder: [String],
        horizons: [Int],
        baseScore: Double? = 0.0,
        learningRate: Double? = 1.0,
        missingSentinel: Double? = nil,
        abstentionContract: ShortHorizonAbstentionContract? = nil,
        horizonTrees: [[[NativeTreeNode]]]
    ) {
        self.componentID = componentID
        self.featureOrder = featureOrder
        self.horizons = horizons
        self.baseScore = baseScore
        self.learningRate = learningRate
        self.missingSentinel = missingSentinel
        self.abstentionContract = abstentionContract
        self.horizonTrees = horizonTrees
    }
}

/// LightGBM tree-traversal scorer for the isolated macOS desktop package.
/// Decoupled from `AegisObservationalCore` so `AegisOfflineParity` carries zero
/// observational/mobile/SwiftData dependencies, while preserving the exact
/// `CompiledLightweightModel.swift` semantics: Float32 feature cast, Float64
/// tree accumulation, NaN/sentinel -> defaultLeft routing, and strict topology checks.
public enum NativeLightGBMScorer {
    public static func validateTree(_ nodes: [NativeTreeNode], featureCount: Int) throws {
        guard !nodes.isEmpty else {
            throw NativeExecutionError.invalidTreeTopology("Empty LightGBM tree")
        }
        var visited = Set<Int>()
        var stack = [0]
        while let idx = stack.popLast() {
            guard nodes.indices.contains(idx) else {
                throw NativeExecutionError.invalidTreeTopology("Out-of-bounds node index \(idx)")
            }
            guard visited.insert(idx).inserted else {
                throw NativeExecutionError.invalidTreeTopology("Cycle or shared child in LightGBM tree at \(idx)")
            }
            let node = nodes[idx]
            if let leaf = node.leafValue {
                guard leaf.isFinite else {
                    throw NativeExecutionError.nonfiniteValue("Nonfinite LightGBM leaf value")
                }
                continue
            }
            if let dt = node.decisionType, dt != "<=" {
                throw NativeExecutionError.unsupportedModelStructure("Unsupported LightGBM decision_type: \(dt)")
            }
            guard let fIdx = node.featureIndex,
                  let thresh = node.threshold,
                  thresh.isFinite,
                  let left = node.leftChild,
                  let right = node.rightChild,
                  fIdx >= 0, fIdx < featureCount,
                  left != right else {
                throw NativeExecutionError.invalidTreeTopology("Malformed LightGBM split node at \(idx)")
            }
            stack.append(left)
            stack.append(right)
        }
    }

    public static func scoreTree(
        _ nodes: [NativeTreeNode],
        features: [Double?],
        missingSentinel: Double?
    ) throws -> Double {
        var idx = 0
        var steps = 0
        while steps < nodes.count {
            let node = nodes[idx]
            if let leaf = node.leafValue {
                return leaf
            }
            guard let fIdx = node.featureIndex,
                  let thresh = node.threshold,
                  let left = node.leftChild,
                  let right = node.rightChild else {
                throw NativeExecutionError.invalidTreeTopology("Malformed LightGBM split node at \(idx)")
            }
            let goLeft: Bool
            if let raw = features[fIdx], raw.isFinite,
               missingSentinel.map({ raw != $0 }) ?? true {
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
        authenticatedArtifactURL: URL,
        inputs: [[Double?]],
        expectedFeatureOrder: [String],
        expectedHorizons: [Int],
        expectedOutputSlots: Int
    ) throws -> (values: [[Double]], validMask: [[Bool]]) {
        let data = try Data(contentsOf: authenticatedArtifactURL)
        let artifact = try JSONDecoder().decode(NativeLightGBMArtifact.self, from: data)
        guard artifact.featureOrder == expectedFeatureOrder else {
            throw NativeExecutionError.invalidInputShape("LightGBM feature order mismatch")
        }
        guard artifact.horizons == expectedHorizons else {
            throw NativeExecutionError.invalidInputShape(
                "LightGBM horizon association mismatch: \(artifact.horizons) != \(expectedHorizons)"
            )
        }
        guard artifact.horizonTrees.count == expectedOutputSlots else {
            throw NativeExecutionError.invalidInputShape(
                "LightGBM output slot count mismatch: \(artifact.horizonTrees.count) != \(expectedOutputSlots)"
            )
        }
        let base = artifact.baseScore ?? 0.0
        let lr = artifact.learningRate ?? 1.0
        guard base.isFinite, lr.isFinite else {
            throw NativeExecutionError.nonfiniteValue("Nonfinite baseScore or learningRate")
        }

        for trees in artifact.horizonTrees {
            for tree in trees {
                try validateTree(tree, featureCount: expectedFeatureOrder.count)
            }
        }

        var results: [[Double]] = []
        var masks: [[Bool]] = []
        results.reserveCapacity(inputs.count)
        masks.reserveCapacity(inputs.count)
        for row in inputs {
            guard row.count == expectedFeatureOrder.count else {
                throw NativeExecutionError.invalidInputShape("Feature row length mismatch")
            }
            var slotVals: [Double] = []
            var slotMask: [Bool] = []
            slotVals.reserveCapacity(expectedOutputSlots)
            slotMask.reserveCapacity(expectedOutputSlots)
            for trees in artifact.horizonTrees {
                var sum = base
                for tree in trees {
                    sum += lr * (try scoreTree(tree, features: row, missingSentinel: artifact.missingSentinel))
                }
                guard sum.isFinite else {
                    throw NativeExecutionError.nonfiniteValue("Nonfinite LightGBM tree sum")
                }
                slotVals.append(sum)
                slotMask.append(true)
            }
            results.append(slotVals)
            masks.append(slotMask)
        }
        if let gate = artifact.abstentionContract {
            let gated = try gate.apply(
                rawQuantiles3Col: results,
                featureRows: inputs,
                featureOrder: expectedFeatureOrder
            )
            return (gated.values, gated.validMask)
        }
        return (results, masks)
    }
}

public struct NativeMaskedOutput: Sendable, Equatable {
    public let values: [[Double]]
    public let validMask: [[Bool]]

    public init(values: [[Double]], validMask: [[Bool]]) {
        self.values = values
        self.validMask = validMask
    }
}

/// Genuine native math for parent blend, 50/50 extended ensemble, calibration, and Method C.
/// Every function computes its own `validMask` independently from actual inputs (never from references).
public enum NativePortfolioCombiner {
    /// Preserves `[48, 2]` frozen weight pairs `[w_broad, w_recent]` without silent normalization.
    public static func parentBlendPairs(
        broad: NativeMaskedOutput,
        recent: NativeMaskedOutput,
        weightPairs: [[Double]]
    ) throws -> NativeMaskedOutput {
        guard broad.values.count == recent.values.count,
              broad.validMask.count == broad.values.count,
              recent.validMask.count == recent.values.count else {
            throw NativeExecutionError.invalidInputShape("Origin count mismatch in parentBlendPairs")
        }
        for pair in weightPairs {
            guard pair.count == 2, pair[0].isFinite, pair[1].isFinite else {
                throw NativeExecutionError.invalidParameters("Invalid [2] parent blend weight pair")
            }
        }
        var outVals: [[Double]] = []
        var outMask: [[Bool]] = []
        for i in 0..<broad.values.count {
            let bRow = broad.values[i]
            let rRow = recent.values[i]
            let bm = broad.validMask[i]
            let rm = recent.validMask[i]
            guard bRow.count == weightPairs.count, rRow.count == weightPairs.count,
                  bm.count == weightPairs.count, rm.count == weightPairs.count else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in parentBlendPairs")
            }
            var rowVals: [Double] = []
            var rowMask: [Bool] = []
            for h in 0..<weightPairs.count {
                let w0 = weightPairs[h][0]
                let w1 = weightPairs[h][1]
                let valid = bm[h] && rm[h] && bRow[h].isFinite && rRow[h].isFinite
                if valid {
                    rowVals.append(w0 * bRow[h] + w1 * rRow[h])
                    rowMask.append(true)
                } else {
                    rowVals.append(0.0)
                    rowMask.append(false)
                }
            }
            outVals.append(rowVals)
            outMask.append(rowMask)
        }
        return NativeMaskedOutput(values: outVals, validMask: outMask)
    }

    public static func parentBlend(
        broad: NativeMaskedOutput,
        recent: NativeMaskedOutput,
        weights: [Double]
    ) throws -> NativeMaskedOutput {
        let pairs = weights.map { [$0, 1.0 - $0] }
        return try parentBlendPairs(broad: broad, recent: recent, weightPairs: pairs)
    }

    public static func extendedEnsemble5050(
        parent: NativeMaskedOutput,
        lstm: NativeMaskedOutput
    ) throws -> NativeMaskedOutput {
        guard parent.values.count == lstm.values.count,
              parent.validMask.count == parent.values.count,
              lstm.validMask.count == lstm.values.count else {
            throw NativeExecutionError.invalidInputShape("Origin count mismatch in extendedEnsemble5050")
        }
        var outVals: [[Double]] = []
        var outMask: [[Bool]] = []
        for i in 0..<parent.values.count {
            let pRow = parent.values[i]
            let lRow = lstm.values[i]
            let pm = parent.validMask[i]
            let lm = lstm.validMask[i]
            guard pRow.count == lRow.count, pm.count == pRow.count, lm.count == lRow.count else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in extendedEnsemble5050")
            }
            var rowVals: [Double] = []
            var rowMask: [Bool] = []
            for h in 0..<pRow.count {
                let valid = pm[h] && lm[h] && pRow[h].isFinite && lRow[h].isFinite
                if valid {
                    rowVals.append(0.5 * pRow[h] + 0.5 * lRow[h])
                    rowMask.append(true)
                } else {
                    rowVals.append(0.0)
                    rowMask.append(false)
                }
            }
            outVals.append(rowVals)
            outMask.append(rowMask)
        }
        return NativeMaskedOutput(values: outVals, validMask: outMask)
    }

    public static func applyCalibration(
        raw: NativeMaskedOutput,
        offsets: [Double],
        pads: [Double]? = nil
    ) throws -> (point: NativeMaskedOutput, low: NativeMaskedOutput?, high: NativeMaskedOutput?) {
        var outVals: [[Double]] = []
        var lowVals: [[Double]] = []
        var highVals: [[Double]] = []
        var outMask: [[Bool]] = []
        if let pads {
            guard pads.count == offsets.count, pads.allSatisfy({ $0.isFinite && $0 >= 0.0 }) else {
                throw NativeExecutionError.invalidParameters("Invalid calibration pads")
            }
        }
        for i in 0..<raw.values.count {
            let row = raw.values[i]
            let rm = raw.validMask[i]
            guard row.count == offsets.count, rm.count == offsets.count else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in applyCalibration")
            }
            var rowVals: [Double] = []
            var loRow: [Double] = []
            var hiRow: [Double] = []
            var rowMask: [Bool] = []
            for h in 0..<offsets.count {
                let valid = rm[h] && row[h].isFinite && offsets[h].isFinite
                if valid {
                    let c = row[h] + offsets[h]
                    rowVals.append(c)
                    if let pads {
                        loRow.append(c - pads[h])
                        hiRow.append(c + pads[h])
                    }
                    rowMask.append(true)
                } else {
                    rowVals.append(0.0)
                    if pads != nil {
                        loRow.append(0.0)
                        hiRow.append(0.0)
                    }
                    rowMask.append(false)
                }
            }
            outVals.append(rowVals)
            if pads != nil {
                lowVals.append(loRow)
                highVals.append(hiRow)
            }
            outMask.append(rowMask)
        }
        let pt = NativeMaskedOutput(values: outVals, validMask: outMask)
        if pads != nil {
            return (
                pt,
                NativeMaskedOutput(values: lowVals, validMask: outMask),
                NativeMaskedOutput(values: highVals, validMask: outMask)
            )
        }
        return (pt, nil, nil)
    }

    public struct MethodCOutput: Sendable, Equatable {
        public let errHat: NativeMaskedOutput
        public let halfWidth: NativeMaskedOutput
        public let low: NativeMaskedOutput
        public let high: NativeMaskedOutput
    }

    /// Preserves `ml_research/phase115/reliability_estimator.py` contract:
    /// `err_hat = max(a + b * |lgbm - lstm|, 1.0)`, `half_width = q * err_hat`.
    public static func methodCUncertainty(
        lgbm: NativeMaskedOutput,
        lstm: NativeMaskedOutput,
        calibratedPoint: NativeMaskedOutput,
        intercepts: [Double],
        slopes: [Double],
        multipliers: [Double]
    ) throws -> MethodCOutput {
        let horizon = intercepts.count
        guard horizon > 0, slopes.count == horizon, multipliers.count == horizon else {
            throw NativeExecutionError.invalidParameters("Invalid Method C parameter array lengths")
        }
        for h in 0..<horizon {
            guard intercepts[h].isFinite, intercepts[h] >= 1.0,
                  slopes[h].isFinite, slopes[h] >= 0.0,
                  multipliers[h].isFinite, multipliers[h] >= 1e-6 else {
                throw NativeExecutionError.invalidParameters("Method C parameter out of bounds at step \(h)")
            }
        }
        guard lgbm.values.count == lstm.values.count,
              lgbm.values.count == calibratedPoint.values.count else {
            throw NativeExecutionError.invalidInputShape("Origin count mismatch in methodCUncertainty")
        }

        var errVals: [[Double]] = []
        var hwVals: [[Double]] = []
        var lowVals: [[Double]] = []
        var highVals: [[Double]] = []
        var masks: [[Bool]] = []

        for i in 0..<lgbm.values.count {
            let gRow = lgbm.values[i], gm = lgbm.validMask[i]
            let lRow = lstm.values[i], lm = lstm.validMask[i]
            let pRow = calibratedPoint.values[i], pm = calibratedPoint.validMask[i]
            guard gRow.count == horizon, lRow.count == horizon, pRow.count == horizon,
                  gm.count == horizon, lm.count == horizon, pm.count == horizon else {
                throw NativeExecutionError.invalidInputShape("Horizon count mismatch in methodCUncertainty")
            }
            var eRow: [Double] = []
            var hRow: [Double] = []
            var loRow: [Double] = []
            var hiRow: [Double] = []
            var mRow: [Bool] = []
            for h in 0..<horizon {
                let valid = gm[h] && lm[h] && pm[h] && gRow[h].isFinite && lRow[h].isFinite && pRow[h].isFinite
                if valid {
                    let dis = abs(gRow[h] - lRow[h])
                    let errHat = max(intercepts[h] + slopes[h] * dis, 1.0)
                    let hw = multipliers[h] * errHat
                    eRow.append(errHat)
                    hRow.append(hw)
                    loRow.append(pRow[h] - hw)
                    hiRow.append(pRow[h] + hw)
                    mRow.append(true)
                } else {
                    eRow.append(0.0)
                    hRow.append(0.0)
                    loRow.append(0.0)
                    hiRow.append(0.0)
                    mRow.append(false)
                }
            }
            errVals.append(eRow)
            hwVals.append(hRow)
            lowVals.append(loRow)
            highVals.append(hiRow)
            masks.append(mRow)
        }
        return MethodCOutput(
            errHat: NativeMaskedOutput(values: errVals, validMask: masks),
            halfWidth: NativeMaskedOutput(values: hwVals, validMask: masks),
            low: NativeMaskedOutput(values: lowVals, validMask: masks),
            high: NativeMaskedOutput(values: highVals, validMask: masks)
        )
    }
}

/// Authenticated on-disk parameter artifact for parent horizon-specific aggregation.
/// Supports both frozen `[48, 2]` `weightPairs` and legacy `[48]` `weights`.
public struct AuthenticatedParentBlendArtifact: Codable, Sendable, Equatable {
    public let componentID: String
    public let dependencyID: String
    public let weights: [Double]?
    public let weightPairs: [[Double]]?

    public init(
        componentID: String,
        dependencyID: String,
        weights: [Double]? = nil,
        weightPairs: [[Double]]? = nil
    ) {
        self.componentID = componentID
        self.dependencyID = dependencyID
        self.weights = weights
        self.weightPairs = weightPairs
    }
}

/// Authenticated on-disk LSTM sidecar metadata binding targetScale, targetCenter, channel order,
/// and optional native preprocessing roles + normalization stats.
public struct AuthenticatedLSTMSidecarArtifact: Codable, Sendable, Equatable {
    public let componentID: String
    public let dependencyID: String
    public let contextLength: Int
    public let channelNames: [String]
    public let channelRoles: [NativeChannelRole]?
    public let channelStats: [NativeChannelStat]?
    public let targetScale: Double
    public let targetCenter: Double

    public init(
        componentID: String,
        dependencyID: String,
        contextLength: Int = 288,
        channelNames: [String],
        channelRoles: [NativeChannelRole]? = nil,
        channelStats: [NativeChannelStat]? = nil,
        targetScale: Double,
        targetCenter: Double
    ) {
        self.componentID = componentID
        self.dependencyID = dependencyID
        self.contextLength = contextLength
        self.channelNames = channelNames
        self.channelRoles = channelRoles
        self.channelStats = channelStats
        self.targetScale = targetScale
        self.targetCenter = targetCenter
    }
}

/// Complete short-horizon quantile clamping, conformal calibration, and abstention gate
/// mirroring `LoadedFrozenBundle.predict` + `AbstentionGate.evaluate` in Python.
public struct ShortHorizonAbstentionContract: Codable, Sendable, Equatable {
    public let conformalHalfPad: Double
    public let maxIntervalWidth: Double?
    public let maxCgmAgeSec: Double
    public let oodBgMin: Double
    public let oodBgMax: Double
    public let oodZMax: Double
    public let requiresInsulin: Bool
    public let oodColIndices: [Int]
    public let trainMedian: [Double]
    public let trainScale: [Double]

    public init(
        conformalHalfPad: Double = 0.0,
        maxIntervalWidth: Double? = nil,
        maxCgmAgeSec: Double = 900.0,
        oodBgMin: Double = 39.0,
        oodBgMax: Double = 450.0,
        oodZMax: Double = 8.0,
        requiresInsulin: Bool = false,
        oodColIndices: [Int] = [],
        trainMedian: [Double] = [],
        trainScale: [Double] = []
    ) {
        self.conformalHalfPad = conformalHalfPad
        self.maxIntervalWidth = maxIntervalWidth
        self.maxCgmAgeSec = maxCgmAgeSec
        self.oodBgMin = oodBgMin
        self.oodBgMax = oodBgMax
        self.oodZMax = oodZMax
        self.requiresInsulin = requiresInsulin
        self.oodColIndices = oodColIndices
        self.trainMedian = trainMedian
        self.trainScale = trainScale
    }

    public func apply(
        rawQuantiles3Col: [[Double]],
        featureRows: [[Double?]],
        featureOrder: [String]
    ) throws -> NativeMaskedOutput {
        guard rawQuantiles3Col.count == featureRows.count else {
            throw NativeExecutionError.invalidInputShape("Origin count mismatch in ShortHorizonAbstentionContract")
        }
        guard oodColIndices.count == trainMedian.count,
              oodColIndices.count == trainScale.count else {
            throw NativeExecutionError.invalidParameters("Mismatched OOD column/median/scale lengths")
        }
        let bgIdx = featureOrder.firstIndex(of: "bg_now")
        let ageIdx = featureOrder.firstIndex(of: "cgm_age_sec")
        let rocIdx = featureOrder.firstIndex(of: "bg_roc_15m")
        let warmupIdx = featureOrder.firstIndex(of: "is_post_gap_warmup")
        let insIdx = featureOrder.firstIndex(of: "insulin_coverage_code")

        var outVals: [[Double]] = []
        var outMask: [[Bool]] = []
        for i in 0..<rawQuantiles3Col.count {
            let q = rawQuantiles3Col[i]
            guard q.count == 3 else {
                throw NativeExecutionError.invalidInputShape("Expected [pt, lo, hi] 3-column short-horizon output")
            }
            let pt = q[0]
            let lo = min(q[1], pt) - conformalHalfPad
            let hi = max(q[2], pt) + conformalHalfPad
            let row = featureRows[i]

            var abstain = !(pt.isFinite && lo.isFinite && hi.isFinite)
            if !abstain {
                guard let bIdx = bgIdx, let aIdx = ageIdx else {
                    outVals.append([0.0, 0.0, 0.0])
                    outMask.append([false, false, false])
                    continue
                }
                let bg = row[bIdx]
                let age = row[aIdx]
                if bg == nil || age == nil || !(bg!.isFinite) || !(age!.isFinite) || age! > maxCgmAgeSec {
                    abstain = true
                } else if let wIdx = warmupIdx, let wu = row[wIdx], wu.isFinite, wu == 1.0 {
                    abstain = true
                } else if requiresInsulin {
                    if let iIdx = insIdx, let cov = row[iIdx], cov.isFinite {
                        if cov <= 0.0 || cov < 2.0 { abstain = true }
                    } else {
                        abstain = true
                    }
                }
                if !abstain {
                    let rocOod: Bool = {
                        guard let rIdx = rocIdx, let r = row[rIdx], r.isFinite else { return false }
                        return abs(r) > 10.0
                    }()
                    var zOod = false
                    if !oodColIndices.isEmpty {
                        var maxZ = -Double.infinity
                        for (j, cIdx) in oodColIndices.enumerated() where cIdx >= 0 && cIdx < row.count {
                            if let v = row[cIdx], v.isFinite, trainScale[j] > 0 {
                                let z = abs(v - trainMedian[j]) / trainScale[j]
                                if z > maxZ { maxZ = z }
                            }
                        }
                        if maxZ.isFinite && maxZ > oodZMax { zOod = true }
                    }
                    if bg! < oodBgMin || bg! > oodBgMax || rocOod || zOod {
                        abstain = true
                    }
                }
                if !abstain, let maxW = maxIntervalWidth, (hi - lo) > maxW {
                    abstain = true
                }
            }
            if abstain {
                outVals.append([0.0, 0.0, 0.0])
                outMask.append([false, false, false])
            } else {
                outVals.append([pt, lo, hi])
                outMask.append([true, true, true])
            }
        }
        return NativeMaskedOutput(values: outVals, validMask: outMask)
    }
}

/// Authenticated on-disk parameter artifact for 48-step calibration (offsets + symmetric floor pads).
public struct AuthenticatedCalibrationArtifact: Codable, Sendable, Equatable {
    public let componentID: String
    public let dependencyID: String
    public let offsets: [Double]
    public let pads: [Double]

    public init(componentID: String, dependencyID: String, offsets: [Double], pads: [Double]) {
        self.componentID = componentID
        self.dependencyID = dependencyID
        self.offsets = offsets
        self.pads = pads
    }
}

/// Authenticated on-disk parameter artifact for Method C uncertainty.
public struct AuthenticatedMethodCArtifact: Codable, Sendable, Equatable {
    public let componentID: String
    public let dependencyID: String
    public let forecastComponentIDs: [String: String]
    public let normalizationID: String
    public let intercepts: [Double]
    public let slopes: [Double]
    public let multipliers: [Double]

    public init(
        componentID: String,
        dependencyID: String,
        forecastComponentIDs: [String: String],
        normalizationID: String,
        intercepts: [Double],
        slopes: [Double],
        multipliers: [Double]
    ) {
        self.componentID = componentID
        self.dependencyID = dependencyID
        self.forecastComponentIDs = forecastComponentIDs
        self.normalizationID = normalizationID
        self.intercepts = intercepts
        self.slopes = slopes
        self.multipliers = multipliers
    }
}

/// 3-branch extended graph artifact mirroring `NativeExtendedResearchGraph.swift`:
/// 72-feature independent + 73-feature horizon-conditioned + 46-feature standardized residual projection.
public struct NativeExtendedGraphArtifact: Codable, Sendable, Equatable {
    public struct ResidualBranch: Codable, Sendable, Equatable {
        public let dependencyID: String
        public let imputer: [Double]
        public let mean: [Double]
        public let scale: [Double]
        public let coefficients: [Double]
        public let intercept: Double
        public let trees: [[NativeTreeNode]]

        public init(
            dependencyID: String,
            imputer: [Double],
            mean: [Double],
            scale: [Double],
            coefficients: [Double],
            intercept: Double,
            trees: [[NativeTreeNode]]
        ) {
            self.dependencyID = dependencyID
            self.imputer = imputer
            self.mean = mean
            self.scale = scale
            self.coefficients = coefficients
            self.intercept = intercept
            self.trees = trees
        }
    }

    public let componentID: String
    public let graphID: String
    public let featureOrder72: [String]
    public let horizons: [Int]
    public let keepMask72: [Bool]
    /// `[horizonIndex][treeIndex][nodeIndex]`
    public let independentTrees: [[[NativeTreeNode]]]
    /// Multi-horizon conditioned booster taking 73 features (`featureOrder72 + ["horizon_minutes"]`).
    public let conditionedTrees: [[NativeTreeNode]]
    public let residualBranches: [ResidualBranch]
    /// `[horizonIndex][3]` convex weights for `[independent, conditioned, residual]`.
    public let branchWeights: [[Double]]

    public init(
        componentID: String,
        graphID: String,
        featureOrder72: [String],
        horizons: [Int],
        keepMask72: [Bool],
        independentTrees: [[[NativeTreeNode]]],
        conditionedTrees: [[NativeTreeNode]],
        residualBranches: [ResidualBranch],
        branchWeights: [[Double]]
    ) {
        self.componentID = componentID
        self.graphID = graphID
        self.featureOrder72 = featureOrder72
        self.horizons = horizons
        self.keepMask72 = keepMask72
        self.independentTrees = independentTrees
        self.conditionedTrees = conditionedTrees
        self.residualBranches = residualBranches
        self.branchWeights = branchWeights
    }
}

public enum NativeExtendedGraphExecutor {
    public static func execute(
        authenticatedArtifactURL: URL,
        inputs72: [[Double?]],
        expectedFeatureOrder72: [String],
        expectedHorizons: [Int]
    ) throws -> NativeMaskedOutput {
        let data = try Data(contentsOf: authenticatedArtifactURL)
        let graph = try JSONDecoder().decode(NativeExtendedGraphArtifact.self, from: data)
        guard graph.featureOrder72.count == 72,
              graph.featureOrder72 == expectedFeatureOrder72,
              graph.keepMask72.count == 72,
              graph.horizons == expectedHorizons,
              graph.independentTrees.count == expectedHorizons.count,
              graph.residualBranches.count == expectedHorizons.count,
              graph.branchWeights.count == expectedHorizons.count else {
            throw NativeExecutionError.invalidInputShape("Extended graph shape or horizon mismatch")
        }
        let keepIndices = graph.keepMask72.indices.filter { graph.keepMask72[$0] }
        guard !keepIndices.isEmpty else {
            throw NativeExecutionError.invalidInputShape("Empty keepMask72 in extended graph")
        }
        for w in graph.branchWeights {
            guard w.count == 3,
                  w.allSatisfy({ $0.isFinite && $0 >= 0.0 && $0 <= 1.0 }),
                  abs(w.reduce(0.0, +) - 1.0) <= 1e-12 else {
                throw NativeExecutionError.invalidParameters("Invalid 3-branch convex weights")
            }
        }
        for trees in graph.independentTrees {
            for t in trees { try NativeLightGBMScorer.validateTree(t, featureCount: 72) }
        }
        for t in graph.conditionedTrees {
            try NativeLightGBMScorer.validateTree(t, featureCount: 73)
        }
        for rb in graph.residualBranches {
            guard rb.imputer.count == keepIndices.count,
                  rb.mean.count == keepIndices.count,
                  rb.scale.count == keepIndices.count,
                  rb.coefficients.count == keepIndices.count,
                  rb.scale.allSatisfy({ $0 > 0.0 && $0.isFinite }),
                  rb.intercept.isFinite else {
                throw NativeExecutionError.invalidParameters("Invalid residual projection parameters")
            }
            for t in rb.trees { try NativeLightGBMScorer.validateTree(t, featureCount: keepIndices.count) }
        }

        var outVals: [[Double]] = []
        var outMask: [[Bool]] = []
        for row in inputs72 {
            guard row.count == 72 else {
                throw NativeExecutionError.invalidInputShape("Expected 72 features per row")
            }
            let floatRow: [Double?] = row.map { $0.map { Double(Float32($0)) } }
            let view: [Double?] = keepIndices.map { row[$0] }
            let floatView: [Double?] = view.map { $0.map { Double(Float32($0)) } }

            var rowVals: [Double] = []
            var rowMask: [Bool] = []
            for hIdx in graph.horizons.indices {
                let hMin = Double(graph.horizons[hIdx])
                var indSum = 0.0
                for t in graph.independentTrees[hIdx] {
                    indSum += try NativeLightGBMScorer.scoreTree(t, features: floatRow, missingSentinel: nil)
                }
                var condSum = 0.0
                for t in graph.conditionedTrees {
                    condSum += try NativeLightGBMScorer.scoreTree(
                        t,
                        features: floatRow + [Double(Float32(hMin))],
                        missingSentinel: nil
                    )
                }
                let rb = graph.residualBranches[hIdx]
                var dot = 0.0
                for k in keepIndices.indices {
                    // Match Python `np.where(np.isfinite(raw), raw, stats)` for nil, NaN, and Inf
                    let v = view[k].flatMap({ $0.isFinite ? $0 : nil }) ?? rb.imputer[k]
                    dot += ((v - rb.mean[k]) / rb.scale[k]) * rb.coefficients[k]
                }
                var resBooster = 0.0
                for t in rb.trees {
                    resBooster += try NativeLightGBMScorer.scoreTree(t, features: floatView, missingSentinel: nil)
                }
                let resPred = dot + rb.intercept + resBooster
                let w = graph.branchWeights[hIdx]
                let blended = w[0] * indSum + w[1] * condSum + w[2] * resPred
                if blended.isFinite {
                    rowVals.append(blended)
                    rowMask.append(true)
                } else {
                    rowVals.append(0.0)
                    rowMask.append(false)
                }
            }
            outVals.append(rowVals)
            outMask.append(rowMask)
        }
        return NativeMaskedOutput(values: outVals, validMask: outMask)
    }
}
