# Future Telemetry Installation Review Checklist (Not Authorized)

**Status:** Pre-installation review gate — **DO NOT INSTALL** on the owner's iPhone without completing every item below and obtaining explicit owner sign-off.

- [ ] **Independent Bundle Identifier:** Verify `Aegis Research` uses a unique bundle ID completely distinct from Trio.
- [ ] **Independent Signing & Provisioning:** Use a separate provisioning profile; never reuse or modify Trio's App Group or entitlements.
- [ ] **No Trio Replacement:** Confirm Xcode/TestFlight/alt-install target cannot overwrite or share container data with Trio.
- [ ] **Empty HealthKit Write Permissions:** Verify `toShare: []` in `LiveHealthKitProvider.swift` and iOS Health permissions UI.
- [ ] **Default-Disabled State:** Confirm app launches in `DISABLED` state until explicit user consent toggle.
- [ ] **Recovery & Removal Procedure:** Confirm uninstalling `Aegis Research` leaves Trio, pump, CGM, and HealthKit data completely intact.
- [ ] **Resource Monitoring:** Verify background `HKObserverQuery` overhead does not trigger iOS thermal/battery throttling.
- [ ] **Independent Engineering Review:** Confirm `git diff main -- Trio/ LoopKit/ Model/ Trio.xcodeproj/ fastlane/ .github/` remains empty.
