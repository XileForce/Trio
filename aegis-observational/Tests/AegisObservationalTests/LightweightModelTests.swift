import XCTest
@testable import AegisObservationalCore

final class LightweightModelTests: XCTestCase {
    func testRidgePreprocessingOrderAndExactDotProduct() throws {
        let model = try load(ridge(coefficients: [0.5, 0.25], intercept: 10))
        let prediction = try model.predict([100, 80])
        XCTAssertEqual(prediction.pointMgDl, 80)
        XCTAssertEqual(prediction.q05, 55)
        XCTAssertEqual(prediction.q95, 105)
        XCTAssertFalse(prediction.abstained)

        let scaled = try load(
            ridge(
                coefficients: [1],
                intercept: 0,
                preprocessing: PreprocessingSpec(
                    imputerMedians: [0],
                    scalerMeans: [10],
                    scalerStds: [0.5]
                ),
                names: ["x"],
                calibration: .none
            )
        )
        XCTAssertEqual(try scaled.predict([100]).pointMgDl, 180)

        let zeroStd = try load(
            ridge(
                coefficients: [1],
                intercept: 0,
                preprocessing: PreprocessingSpec(
                    imputerMedians: [0],
                    scalerMeans: [0],
                    scalerStds: [0]
                ),
                names: ["x"],
                calibration: .none
            )
        )
        XCTAssertEqual(try zeroStd.predict([4]).pointMgDl, 4)

        let imputed = try load(
            ridge(
                coefficients: [1],
                intercept: 0,
                preprocessing: PreprocessingSpec(imputerMedians: [80]),
                names: ["x"],
                calibration: .none,
                minFiniteFeatures: 0
            )
        )
        XCTAssertEqual(try imputed.predict([-999]).pointMgDl, 80)

        let ordered = try load(ridge(coefficients: [2, 3], intercept: 0, calibration: .none))
        XCTAssertEqual(try ordered.predict([4, 5]).pointMgDl, 23)
    }

    func testLightGBMMissingRulesDirectImputeAndHybridCrossing() throws {
        let missingLeft = try load(treeModel(defaultLeft: true))
        XCTAssertEqual(try missingLeft.predict([-999]).pointMgDl, -3)
        XCTAssertEqual(try missingLeft.predict([0]).pointMgDl, -3)
        XCTAssertEqual(try missingLeft.predict([1]).pointMgDl, 4)

        let missingRight = try load(treeModel(defaultLeft: false))
        XCTAssertEqual(try missingRight.predict([-999]).pointMgDl, 4)

        let noneType = try load(treeModel(defaultLeft: true, missingType: "None", threshold: -1))
        XCTAssertEqual(try noneType.predict([-999]).pointMgDl, 4)

        let zeroType = try load(treeModel(defaultLeft: true, missingType: "Zero", threshold: -1))
        XCTAssertEqual(try zeroType.predict([0]).pointMgDl, -3)
        XCTAssertEqual(try zeroType.predict([1e-40]).pointMgDl, -3)
        XCTAssertEqual(try zeroType.predict([1]).pointMgDl, 4)
        XCTAssertEqual(try zeroType.predict([-999]).pointMgDl, -3)

        var direct = treeModel(defaultLeft: false, threshold: 10)
        direct.preprocessing = PreprocessingSpec(imputerMedians: [1_000])
        let notImputed = try load(direct)
        XCTAssertEqual(try notImputed.predict([5]).pointMgDl, -3)

        var hybrid = ridge(coefficients: [0], intercept: 10, names: ["x"], calibration: .none)
        hybrid.modelFamily = "lightgbm_hybrid_ridge"
        hybrid.trees = TreeBooster(trees: [leafTree(2.5)])
        hybrid.quantileHeads = [
            "0.05": QuantileHead(trees: TreeBooster(trees: [leafTree(9)])),
            "0.95": QuantileHead(trees: TreeBooster(trees: [leafTree(6)])),
        ]
        let hybridModel = try load(hybrid)
        let hybridPrediction = try hybridModel.predict([5])
        XCTAssertEqual(hybridPrediction.pointMgDl, 12.5)
        XCTAssertEqual(hybridPrediction.q05, 12.5)
        XCTAssertEqual(hybridPrediction.q95, 16)

        var additive = treeModel(defaultLeft: true)
        additive.trees = TreeBooster(trees: [leafTree(10)])
        additive.quantileHeads = [
            "0.05": QuantileHead(trees: TreeBooster(trees: [leafTree(8)])),
            "0.95": QuantileHead(trees: TreeBooster(trees: [leafTree(12)])),
        ]
        additive.calibration = CalibrationSpec(method: "additive", lowerOffset: -1, upperOffset: -3)
        let calibrated = try load(additive)
        let calibratedPrediction = try calibrated.predict([0])
        XCTAssertEqual(calibratedPrediction.pointMgDl, 10)
        XCTAssertEqual(calibratedPrediction.q05, 7)
        XCTAssertEqual(calibratedPrediction.q95, 9)

        let conformal = ridge(
            coefficients: [0],
            intercept: 10,
            names: ["x"],
            calibration: CalibrationSpec(method: "split_conformal", qHat: 1.25)
        )
        let conformalModel = try load(conformal)
        let conformalPrediction = try conformalModel.predict([0])
        XCTAssertEqual(conformalPrediction.pointMgDl, 10)
        XCTAssertEqual(conformalPrediction.q05, 8.75)
        XCTAssertEqual(conformalPrediction.q95, 11.25)
    }

    func testAbstentionAndRejectionOfMalformedArtifacts() throws {
        var missing = treeModel(defaultLeft: true)
        missing.abstention = AbstentionSpec(
            minFiniteFeatures: 0,
            maxMissingFraction: 0.5,
            minCgmMgDl: -50,
            maxCgmMgDl: 400
        )
        let abstaining = try load(missing)
        let abstained = try abstaining.predict([-999])
        XCTAssertTrue(abstained.abstained)
        XCTAssertNil(abstained.pointMgDl)
        XCTAssertEqual(abstained.abstentionReason, "missing_fraction")

        let low = try load(
            ridge(
                coefficients: [0],
                intercept: 10,
                names: ["bg_now"],
                calibration: .none,
                minCgm: 40,
                maxCgm: 400
            )
        )
        XCTAssertEqual(try low.predict([20]).abstentionReason, "outside_range")
        XCTAssertEqual(try low.predict([100]).pointMgDl, 10)
        XCTAssertNil(try low.predict([Double.nan]).abstentionReason)

        let sealed = try ridge(coefficients: [1], intercept: 0, names: ["x"], calibration: .none).sealed()
        var broken = sealed
        broken.ridge?.intercept = 2
        XCTAssertThrowsError(try LightweightResearchModel(artifact: broken)) { error in
            XCTAssertEqual(error as? LightweightModelError, .hashMismatch)
        }

        var nan = treeModel(defaultLeft: true)
        nan.trees = TreeBooster(trees: [LightweightTree(nodes: [
            .split(nodeID: 0, feature: 0, threshold: .nan, left: 1, right: 2, defaultLeft: true),
            .leaf(-3, nodeID: 1),
            .leaf(4, nodeID: 2),
        ])])
        XCTAssertThrowsError(try nan.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .malformed("nan_threshold"))
        }

        var categorical = treeModel(defaultLeft: true)
        categorical.trees?.trees[0].nodes[0].decisionType = "=="
        XCTAssertThrowsError(try categorical.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .malformed("decision_type"))
        }

        var tooMany = treeModel(defaultLeft: true)
        tooMany.trees = TreeBooster(
            trees: (0..<(LightweightModelLimits.maxTrees + 1)).map { _ in leafTree(1) }
        )
        XCTAssertThrowsError(try tooMany.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .bounds("tree_count"))
        }

        var deep = treeModel(defaultLeft: true)
        var nodes: [LightweightNode] = []
        for index in 0..<8 {
            nodes.append(.split(
                nodeID: index,
                feature: 0,
                threshold: 0,
                left: index + 1,
                right: 9 + index,
                defaultLeft: true
            ))
        }
        nodes.append(.split(nodeID: 8, feature: 0, threshold: 0, left: 18, right: 17, defaultLeft: true))
        for offset in 0..<10 {
            nodes.append(.leaf(0, nodeID: 9 + offset))
        }
        deep.trees = TreeBooster(trees: [LightweightTree(nodes: nodes)])
        XCTAssertThrowsError(try deep.sealed()) { error in
            XCTAssertEqual(error as? LightweightModelError, .bounds("depth"))
        }

        var other = ridge(coefficients: [1], intercept: 0, names: ["x"], calibration: .none)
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
        let data = try sealed.canonicalData()
        let model = try LightweightResearchModel(artifactData: data)
        XCTAssertEqual(model.provenance.prohibitedForTreatment, true)
        XCTAssertEqual(model.provenance.intendedUse, ResearchSchema.requiredModelUse)
        return model
    }

    private func ridge(
        coefficients: [Double],
        intercept: Double,
        preprocessing: PreprocessingSpec? = nil,
        names: [String]? = nil,
        calibration: CalibrationSpec = CalibrationSpec(
            method: "fixed_offset",
            lowerOffset: -25,
            upperOffset: 25
        ),
        minFiniteFeatures: Int = 0,
        minCgm: Double = -50,
        maxCgm: Double = 400
    ) -> LightweightModelArtifact {
        let featureNames = names ?? (coefficients.count == 2 ? ["a", "b"] : ["x"])
        return LightweightModelArtifact(
            modelID: "ridge-fixture",
            modelFamily: "ridge_ar",
            horizonMinutes: 30,
            featureNames: featureNames,
            missingSentinel: -999,
            preprocessing: preprocessing ?? PreprocessingSpec(imputerMedians: Array(repeating: 0, count: featureNames.count)),
            calibration: calibration,
            abstention: AbstentionSpec(
                minFiniteFeatures: minFiniteFeatures,
                maxMissingFraction: 1,
                minCgmMgDl: minCgm,
                maxCgmMgDl: maxCgm
            ),
            ridge: RidgeSpec(intercept: intercept, coefficients: coefficients)
        )
    }

    private func treeModel(
        defaultLeft: Bool,
        missingType: String = "NaN",
        threshold: Double = 0
    ) -> LightweightModelArtifact {
        LightweightModelArtifact(
            modelID: "tree-fixture",
            modelFamily: "lightgbm_direct",
            horizonMinutes: 30,
            featureNames: ["x"],
            missingSentinel: -999,
            preprocessing: PreprocessingSpec(imputerMedians: [0]),
            calibration: .none,
            abstention: AbstentionSpec(
                minFiniteFeatures: 0,
                maxMissingFraction: 1,
                minCgmMgDl: -50,
                maxCgmMgDl: 400
            ),
            trees: TreeBooster(trees: [LightweightTree(nodes: [
                .split(
                    nodeID: 0,
                    feature: 0,
                    threshold: threshold,
                    left: 1,
                    right: 2,
                    defaultLeft: defaultLeft,
                    missingType: missingType
                ),
                .leaf(-3, nodeID: 1),
                .leaf(4, nodeID: 2),
            ])]),
            quantileHeads: [
                "0.05": QuantileHead(trees: TreeBooster(trees: [leafTree(-3)])),
                "0.95": QuantileHead(trees: TreeBooster(trees: [leafTree(4)])),
            ]
        )
    }

    private func leafTree(_ value: Double) -> LightweightTree {
        LightweightTree(nodes: [.leaf(value, nodeID: 0)])
    }
}
