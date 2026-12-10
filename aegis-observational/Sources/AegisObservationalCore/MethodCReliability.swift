import Foundation

public enum MethodCReliabilityError: Error, Equatable, Sendable {
    case safetyContractViolation(String)
    case identityMismatch(String)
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
        forecastComponentIDs: [String: String]? = nil,
        normalizationID: String? = nil
    ) throws -> Result {
        guard researchOnly, prohibitedForTreatment else {
            throw MethodCReliabilityError.safetyContractViolation(
                "Reliability artifact violates research-only safety."
            )
        }
        if let providedIDs = forecastComponentIDs, providedIDs != self.forecastComponentIDs {
            throw MethodCReliabilityError.identityMismatch("Forecast component identity mismatch.")
        }
        if let providedNorm = normalizationID, providedNorm != self.normalizationID {
            throw MethodCReliabilityError.identityMismatch("Normalization identity mismatch.")
        }
        let horizon = intercepts.count
        guard disagreementSlopes.count == horizon,
              conformalMultipliers.count == horizon,
              lgbmPred.count == horizon,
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
            guard let lg = lgbmPred[idx], lg.isFinite,
                  let ls = lstmPred[idx], ls.isFinite,
                  let pt = pointForecast[idx], pt.isFinite
            else {
                pts.append(nil)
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
            guard a.isFinite, b.isFinite, q.isFinite, q >= 0 else {
                pts.append(nil)
                errs.append(nil)
                hws.append(nil)
                los.append(nil)
                his.append(nil)
                mask.append(false)
                continue
            }
            let dis = abs(lg - ls)
            let errHat = max(a + b * dis, 1.0)
            let hw = q * errHat
            let lo = pt - hw
            let hi = pt + hw
            guard lo <= pt, pt <= hi else {
                pts.append(nil)
                errs.append(nil)
                hws.append(nil)
                los.append(nil)
                his.append(nil)
                mask.append(false)
                continue
            }
            pts.append(pt)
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
