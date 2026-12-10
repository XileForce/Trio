import Foundation

public enum MethodCReliabilityError: Error, Equatable, Sendable {
    case safetyContractViolation(String)
    case identityMismatch(String)
    case invalidCoefficients(String)
    case shapeMismatch(String)
}

/// Portable mathematical verification of Method C disagreement-based uncertainty.
/// Mirrors `ml_research/phase115/reliability_estimator.py`.
/// Synthetic coefficients only; prohibited from treatment influence.
public struct SyntheticMethodCReliability: Sendable, Equatable {
    public let intercepts: [Double]
    public let disagreementSlopes: [Double]
    public let conformalMultipliers: [Double]
    public let forecastComponentIDs: [String: String]
    public let normalizationID: String
    public let researchOnly: Bool
    public let prohibitedForTreatment: Bool

    public struct Result: Sendable, Equatable {
        public let point: [Double?]
        public let errHat: [Double?]
        public let halfWidth: [Double?]
        public let low: [Double?]
        public let high: [Double?]
        public let validMask: [Bool]
    }

    public init(
        intercepts: [Double],
        disagreementSlopes: [Double],
        conformalMultipliers: [Double],
        forecastComponentIDs: [String: String],
        normalizationID: String,
        researchOnly: Bool = true,
        prohibitedForTreatment: Bool = true
    ) {
        self.intercepts = intercepts
        self.disagreementSlopes = disagreementSlopes
        self.conformalMultipliers = conformalMultipliers
        self.forecastComponentIDs = forecastComponentIDs
        self.normalizationID = normalizationID
        self.researchOnly = researchOnly
        self.prohibitedForTreatment = prohibitedForTreatment
    }

    public func predictUncertainty(
        lgbmPred: [Double?],
        lstmPred: [Double?],
        pointForecast: [Double?],
        forecastComponentIDs: [String: String],
        normalizationID: String
    ) throws -> Result {
        guard researchOnly, prohibitedForTreatment else {
            throw MethodCReliabilityError.safetyContractViolation(
                "Reliability artifact violates research-only safety."
            )
        }
        guard !forecastComponentIDs.isEmpty,
              forecastComponentIDs == self.forecastComponentIDs
        else {
            throw MethodCReliabilityError.identityMismatch("Forecast component identity mismatch.")
        }
        guard !normalizationID.isEmpty,
              normalizationID == self.normalizationID
        else {
            throw MethodCReliabilityError.identityMismatch("Normalization identity mismatch.")
        }
        let horizon = intercepts.count
        guard horizon > 0,
              disagreementSlopes.count == horizon,
              conformalMultipliers.count == horizon
        else {
            throw MethodCReliabilityError.invalidCoefficients(
                "Invalid or empty Method C coefficient arrays."
            )
        }
        for idx in 0..<horizon {
            let a = intercepts[idx]
            let b = disagreementSlopes[idx]
            let q = conformalMultipliers[idx]
            guard a.isFinite, a >= 1.0,
                  b.isFinite, b >= 0.0,
                  q.isFinite, q >= 1e-6
            else {
                throw MethodCReliabilityError.invalidCoefficients(
                    "Non-finite or out-of-range Method C coefficient at index \(idx)."
                )
            }
        }
        guard lgbmPred.count == horizon,
              lstmPred.count == horizon,
              pointForecast.count == horizon
        else {
            throw MethodCReliabilityError.shapeMismatch(
                "Expected horizon length \(horizon) across all arrays."
            )
        }

        var pts: [Double?] = []
        var errs: [Double?] = []
        var hws: [Double?] = []
        var los: [Double?] = []
        var his: [Double?] = []
        var mask: [Bool] = []
        pts.reserveCapacity(horizon)
        errs.reserveCapacity(horizon)
        hws.reserveCapacity(horizon)
        los.reserveCapacity(horizon)
        his.reserveCapacity(horizon)
        mask.reserveCapacity(horizon)

        for idx in 0..<horizon {
            let ptOpt: Double? = {
                if let p = pointForecast[idx], p.isFinite { return p }
                return nil
            }()
            pts.append(ptOpt)

            guard let pt = ptOpt,
                  let lg = lgbmPred[idx], lg.isFinite,
                  let ls = lstmPred[idx], ls.isFinite
            else {
                errs.append(nil)
                hws.append(nil)
                los.append(nil)
                his.append(nil)
                mask.append(false)
                continue
            }
            let a = intercepts[idx]
            let b = disagreementSlopes[idx]
            let q = conformalMultipliers[idx]
            let dis = abs(lg - ls)
            let errHat = max(a + b * dis, 1.0)
            let hw = q * errHat
            let lo = pt - hw
            let hi = pt + hw
            guard dis.isFinite,
                  errHat.isFinite,
                  hw.isFinite,
                  lo.isFinite,
                  hi.isFinite,
                  lo <= pt,
                  pt <= hi
            else {
                errs.append(nil)
                hws.append(nil)
                los.append(nil)
                his.append(nil)
                mask.append(false)
                continue
            }
            errs.append(errHat)
            hws.append(hw)
            los.append(lo)
            his.append(hi)
            mask.append(true)
        }

        return Result(
            point: pts,
            errHat: errs,
            halfWidth: hws,
            low: los,
            high: his,
            validMask: mask
        )
    }
}
