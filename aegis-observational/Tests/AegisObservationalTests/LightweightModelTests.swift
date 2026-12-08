import XCTest
@testable import AegisObservationalCore

final class LightweightModelTests: XCTestCase {
    func testRidgePreprocessingOrderAndExactDotProduct() throws {
        let model = try load(ridge(coefficients: [0.5, 0.25], intercept: 10))
        let prediction = try model.predict([100, 80])
        XCTAssertEqual(prediction.pointMgDl, 80)
        XCTAssertFalse(prediction.abstained)
        XCTAssertTrue(prediction.quantiles.isEmpty)

        let scaled = try load(
            ridge(
                coefficients: [1],
                intercept: 0,
                preprocessing: PreprocessingSpec(scale: ["x": 2], center: ["x": 10]),
                names: ["x"]
            )
        )
        XCTAssertEqual(try scaled.predict([100]).pointMgDl, 180)

        let imputed = try load(
            ridge(
                coefficients: [1],
                intercept: 0,
                preprocessing: PreprocessingSpec(impute: ["x": 80]),
                names: ["x"]
            )
        )
        XCTAssertEqual(try imputed.predict([-999]).pointMgDl, 80)

        let ordered = try load(ridge(coefficients: [2, 3], intercept: 0))
        XCTAssertEqual(try ordered.predict([4, 5]).pointMgDl, 23)
    }

    func testLightGBMMissingBranchThresholdAndHybridQuantiles() throws {
        let missingLeft = try load(treeModel(defaultLeft: true))
        XCTAssertEqual(try missingLeft.predict([-999]).pointMgDl, -3)
        XCTAssertEqual(try missingLeft.predict([0]).pointMgDl, -3)
        XCTAssertEqual(try missingLeft.predict([1]).pointMgDl, 4)

        let missingRight = try load(treeModel(defaultLeft: false))
        XCTAssertEqual(try missingRight.predict([-999]).pointMgDl, 4)

        var hybrid = ridge(coefficients: [0], intercept: 10, names: ["x"])
        hybrid.modelFamily = "lightgbm_hybrid_ridge"
        hybrid.trees = [leafTree(2.5)]
        hybrid.baseScore = 0
        hybrid.learningRate = 1
        hybrid.quantileHeads = [
            QuantileHead(quantile: "0.1", offset: -4),
            QuantileHead(quantile: "0.9", offset: 6),
        ]
        let hybridModel = try load(hybrid)
        let hybridPrediction = try hybridModel.predict([5])
        XCTAssertEqual(hybridPrediction.pointMgDl, 12.5)
        XCTAssertEqual(hybridPrediction.quantiles["0.1"], 8.5)
        XCTAssertEqual(hybridPrediction.quantiles["0.9"], 18.5)

        var calibrated = ridge(coefficients: [0], intercept: 10, names: ["x"])
        calibrated.calibration = CalibrationSpec(kind: "linear", scale: 2, bias: 1)
        calibrated.quantileHeads = [QuantileHead(quantile: "0.5", offset: -1)]
        calibrated.abstention = AbstentionSpec(maxMissingFraction: 1, minimumMgDl: 0, maximumMgDl: 400)
        let calibratedModel = try load(calibrated)
        let calibratedPrediction = try calibratedModel.predict([0])
        XCTAssertEqual(calibratedPrediction.pointMgDl, 21)
        XCTAssertEqual(calibratedPrediction.quantiles["0.5"], 20)
    }

    func testAbstentionAndRejectionOfMalformedArtifacts() throws {
        var missing = treeModel(defaultLeft: true)
        missing.abstention = AbstentionSpec(maxMissingFraction: 0.5, minimumMgDl: 0, maximumMgDl: 400)
        let abstaining = try load(missing)
        let abstained = try abstaining.predict([-999])
        XCTAssertTrue(abstained.abstained)
        XCTAssertNil(abstained.pointMgDl)
        XCTAssertEqual(abstained.abstentionReason, "missing_fraction")

        var low = ridge(coefficients: [0], intercept: 10, names: ["x"])
        low.abstention = AbstentionSpec(maxMissingFraction: 1, minimumMgDl: 50, maximumMgDl: 400)
        let ranged = try load(low)
        XCTAssertEqual(try ranged.predict([0]).abstentionReason, "outside_range")

        let sealed = try ridge(coefficients: [1], intercept: 0, names: ["x"]).sealed()
        var broken = sealed
        broken.learningRate = 2
        XCTAssertThrowsError(try LightweightResearchModel(artifact: broken)) { error in
            XCTAssertEqual(error as? LightweightModelError, .hashMismatch)
        }

        var nan = treeModel(defaultLeft: true)
        nan.trees = [LightweightTree(nodes: [
            .split(feature: 0, threshold: .nan, left: 1, right: 2, defaultLeft: true),
            .leaf(-3),
            .leaf(4),
        ])]
        XCTAssertThrowsError(try nan.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .malformed("nan_threshold"))
        }

        var tooMany = treeModel(defaultLeft: true)
        tooMany.trees = (0..<(LightweightModelLimits.maxTrees + 1)).map { _ in leafTree(1) }
        XCTAssertThrowsError(try tooMany.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .bounds("tree_count"))
        }

        var deep = treeModel(defaultLeft: true)
        var nodes: [LightweightNode] = []
        for index in 0..<8 {
            nodes.append(.split(feature: 0, threshold: 0, left: index + 1, right: 9 + index, defaultLeft: true))
        }
        nodes.append(.split(feature: 0, threshold: 0, left: 18, right: 17, defaultLeft: true))
        for _ in 0..<10 {
            nodes.append(.leaf(0))
        }
        deep.trees = [LightweightTree(nodes: nodes)]
        XCTAssertThrowsError(try deep.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .bounds("depth"))
        }

        var other = ridge(coefficients: [1], intercept: 0, names: ["x"])
        other.modelFamily = "xgboost"
        XCTAssertThrowsError(try other.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .unsupportedFamily("xgboost"))
        }

        XCTAssertThrowsError(try LightweightResearchModel(artifactData: Data("[]".utf8))) { error in
            XCTAssertEqual(error as? LightweightModelError, .malformed("undecodable"))
        }
    }

    private func load(_ artifact: LightweightModelArtifact) throws -> LightweightResearchModel {
        let sealed = try artifact.sealed()
        let data = try CanonicalJSON.encode(sealed)
        let model = try LightweightResearchModel(artifactData: data)
        XCTAssertEqual(model.provenance.prohibitedForTreatment, true)
        XCTAssertEqual(model.provenance.intendedUse, ResearchSchema.requiredModelUse)
        return model
    }

    private func ridge(
        coefficients: [Double],
        intercept: Double,
        preprocessing: PreprocessingSpec = PreprocessingSpec(),
        names: [String]? = nil
    ) -> LightweightModelArtifact {
        let featureNames = names ?? (coefficients.count == 2 ? ["a", "b"] : ["x"])
        return LightweightModelArtifact(
            modelID: "ridge-fixture",
            modelFamily: "ridge_ar",
            horizonMinutes: 30,
            featureNames: featureNames,
            missingSentinel: -999,
            preprocessing: preprocessing,
            ridge: RidgeSpec(intercept: intercept, coefficients: coefficients),
            baseScore: 7,
            learningRate: 0.5,
            abstention: AbstentionSpec(maxMissingFraction: 1, minimumMgDl: 0, maximumMgDl: 400)
        )
    }

    private func treeModel(defaultLeft: Bool) -> LightweightModelArtifact {
        LightweightModelArtifact(
            modelID: "tree-fixture",
            modelFamily: "lightgbm_direct",
            horizonMinutes: 30,
            featureNames: ["x"],
            missingSentinel: -999,
            trees: [LightweightTree(nodes: [
                .split(feature: 0, threshold: 0, left: 1, right: 2, defaultLeft: defaultLeft),
                .leaf(-3),
                .leaf(4),
            ])],
            baseScore: 0,
            learningRate: 1,
            abstention: AbstentionSpec(maxMissingFraction: 1, minimumMgDl: -50, maximumMgDl: 400)
        )
    }

    private func leafTree(_ value: Double) -> LightweightTree {
        LightweightTree(nodes: [.leaf(value)])
    }
}
