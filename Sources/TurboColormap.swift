import SwiftUI

/// The Turbo colormap, the same polynomial approximation as `turbo` in Shaders.metal, for the color bar.
///
/// Polynomial approximation by Ruofei Du of Anton Mikhailov's design:
/// https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d476c7
/// Copyright 2019 Google LLC. SPDX-License-Identifier: Apache-2.0
enum TurboColormap {
    static func color(_ x: Double) -> Color {
        let x = min(max(x, 0), 1)
        let v4 = SIMD4(1, x, x * x, x * x * x)
        let v2 = SIMD2(v4.z, v4.w) * v4.z
        func channel(_ c4: SIMD4<Double>, _ c2: SIMD2<Double>) -> Double {
            min(max((v4 * c4).sum() + (v2 * c2).sum(), 0), 1)
        }
        return Color(
            .sRGB,
            red: channel(SIMD4(0.13572138, 4.61539260, -42.66032258, 132.13108234), SIMD2(-152.94239396, 59.28637943)),
            green: channel(SIMD4(0.09140261, 2.19418839, 4.84296658, -14.18503333), SIMD2(4.27729857, 2.82956604)),
            blue: channel(SIMD4(0.10667330, 12.64194608, -60.58204836, 110.36276771), SIMD2(-89.90310912, 27.34824973)))
    }

    /// Near on the left (red), far on the right (blue), as the depth view maps them.
    static let nearToFar = LinearGradient(
        stops: (0...32).map { i in
            let t = Double(i) / 32
            return Gradient.Stop(color: color(1 - t), location: t)
        },
        startPoint: .leading, endPoint: .trailing)
}
