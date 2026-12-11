import Foundation
#if canImport(CryptoKit)
import CryptoKit
#endif

/// SHA-256 with a hardware-accelerated Apple backend where available.
///
/// On Apple platforms CryptoKit provides the same FIPS 180-4 digest using
/// hardware acceleration. The portable reference implementation is retained
/// for platforms without CryptoKit (e.g. Linux) and remains directly
/// exercised on Apple hosts so cross-platform parity stays verifiable.
/// Both backends implement the same algorithm, so receipts, archive hashes
/// and fixture identities are unchanged.
///
/// Justified import: CryptoKit is Apple's established cryptography
/// implementation. It is used exclusively for SHA-256 integrity hashing of
/// synthetic research artifacts; no TLS, keychain or device-crypto features
/// are touched. Scoped narrowly to this file.
public enum SHA256Digest {
    public static func hex(_ data: Data) -> String {
        digest(data).map { String(format: "%02x", $0) }.joined()
    }

    public static func digest(_ data: Data) -> [UInt8] {
        #if canImport(CryptoKit)
        return Array(CryptoKit.SHA256.hash(data: data))
        #else
        return PortableSHA256.digest(data)
        #endif
    }

    /// Explicit portable-backend digest. Used on platforms without CryptoKit
    /// and by parity tests that verify both backends agree on Apple hosts.
    public static func portableDigest(_ data: Data) -> [UInt8] {
        PortableSHA256.digest(data)
    }

    public static func portableHex(_ data: Data) -> String {
        portableDigest(data).map { String(format: "%02x", $0) }.joined()
    }

    /// Whether the accelerated backend serves `digest(_:)`.
    public static var usesAcceleratedBackend: Bool {
        #if canImport(CryptoKit)
        return true
        #else
        return false
        #endif
    }
}

/// Byte-oriented portable SHA-256 reference implementation.
/// Kept for non-Apple platforms and as the cross-check reference for the
/// accelerated backend.
public enum PortableSHA256 {
    public static func hex(_ data: Data) -> String {
        digest(data).map { String(format: "%02x", $0) }.joined()
    }

    public static func digest(_ data: Data) -> [UInt8] {
        var state = State()
        data.withUnsafeBytes { raw in
            state.update(raw.bindMemory(to: UInt8.self))
        }
        return state.finalize()
    }

    private struct State {
        var h: [UInt32] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ]
        var buffer = [UInt8](repeating: 0, count: 64)
        var bufferCount = 0
        var bitLength: UInt64 = 0

        private static let k: [UInt32] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ]

        mutating func update(_ bytes: UnsafeBufferPointer<UInt8>) {
            var index = 0
            while index < bytes.count {
                buffer[bufferCount] = bytes[index]
                bufferCount += 1
                index += 1
                if bufferCount == 64 {
                    compress(buffer)
                    bitLength &+= 512
                    bufferCount = 0
                }
            }
        }

        mutating func finalize() -> [UInt8] {
            let totalBits = bitLength &+ UInt64(bufferCount) &* 8
            buffer[bufferCount] = 0x80
            bufferCount += 1
            if bufferCount > 56 {
                while bufferCount < 64 {
                    buffer[bufferCount] = 0
                    bufferCount += 1
                }
                compress(buffer)
                bufferCount = 0
            }
            while bufferCount < 56 {
                buffer[bufferCount] = 0
                bufferCount += 1
            }
            for shift in stride(from: 56, through: 0, by: -8) {
                buffer[bufferCount] = UInt8((totalBits >> UInt64(shift)) & 0xff)
                bufferCount += 1
            }
            compress(buffer)
            var out: [UInt8] = []
            out.reserveCapacity(32)
            for word in h {
                out.append(UInt8((word >> 24) & 0xff))
                out.append(UInt8((word >> 16) & 0xff))
                out.append(UInt8((word >> 8) & 0xff))
                out.append(UInt8(word & 0xff))
            }
            return out
        }

        private mutating func compress(_ block: [UInt8]) {
            var w = [UInt32](repeating: 0, count: 64)
            for i in 0..<16 {
                let j = i * 4
                w[i] = (UInt32(block[j]) << 24)
                    | (UInt32(block[j + 1]) << 16)
                    | (UInt32(block[j + 2]) << 8)
                    | UInt32(block[j + 3])
            }
            for i in 16..<64 {
                let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
                let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
                w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
            }
            var a = h[0], b = h[1], c = h[2], d = h[3]
            var e = h[4], f = h[5], g = h[6], hh = h[7]
            for i in 0..<64 {
                let s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
                let ch = (e & f) ^ ((~e) & g)
                let temp1 = hh &+ s1 &+ ch &+ Self.k[i] &+ w[i]
                let s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
                let maj = (a & b) ^ (a & c) ^ (b & c)
                let temp2 = s0 &+ maj
                hh = g
                g = f
                f = e
                e = d &+ temp1
                d = c
                c = b
                b = a
                a = temp1 &+ temp2
            }
            h[0] &+= a
            h[1] &+= b
            h[2] &+= c
            h[3] &+= d
            h[4] &+= e
            h[5] &+= f
            h[6] &+= g
            h[7] &+= hh
        }

        private func rotr(_ value: UInt32, _ count: UInt32) -> UInt32 {
            (value >> count) | (value << (32 - count))
        }
    }
}

enum CanonicalJSON {
    static func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(value)
    }
}
