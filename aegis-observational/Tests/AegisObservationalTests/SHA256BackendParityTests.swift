import XCTest
@testable import AegisObservationalCore

/// Verifies the accelerated SHA-256 backend and the portable reference
/// implementation produce identical full 256-bit digests. The portable
/// backend remains the implementation on platforms without CryptoKit, so
/// cross-platform reproducibility depends on this parity.
final class SHA256BackendParityTests: XCTestCase {
    func testKnownAnswerVectors() {
        XCTAssertEqual(
            SHA256Digest.hex(Data()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        XCTAssertEqual(
            SHA256Digest.hex(Data("abc".utf8)),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
        XCTAssertEqual(
            SHA256Digest.hex(Data(repeating: 0x61, count: 55)),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        )
        XCTAssertEqual(
            SHA256Digest.hex(Data(repeating: 0x61, count: 56)),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
        )
        XCTAssertEqual(
            SHA256Digest.hex(Data(repeating: 0x61, count: 64)),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        )
    }

    func testPortableBackendMatchesKnownAnswers() {
        XCTAssertEqual(
            SHA256Digest.portableHex(Data()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        XCTAssertEqual(
            SHA256Digest.portableHex(Data("abc".utf8)),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
    }

    func testBackendsAgreeAcrossPaddingBoundariesAndLargeInputs() {
        var sizes = Array(stride(from: 0, through: 200, by: 1))
        sizes.append(contentsOf: [4096, 65_536, 1_048_576, 3 * 1_048_576])
        for size in sizes {
            var state: UInt64 = UInt64(size) &+ 0x9E3779B97F4A7C15
            let data = Data((0..<size).map { _ -> UInt8 in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                return UInt8(truncatingIfNeeded: state >> 33)
            })
            XCTAssertEqual(
                SHA256Digest.digest(data),
                SHA256Digest.portableDigest(data),
                "backend mismatch at \(size) bytes"
            )
        }
    }

    #if canImport(CryptoKit)
    func testAcceleratedBackendIsActiveOnAppleHosts() {
        XCTAssertTrue(SHA256Digest.usesAcceleratedBackend)
    }
    #endif

    func testTamperingStillDetected() {
        let original = Data("synthetic archive payload".utf8)
        var mutated = original
        mutated[mutated.startIndex] ^= 0x01
        XCTAssertNotEqual(SHA256Digest.hex(original), SHA256Digest.hex(mutated))
    }
}
