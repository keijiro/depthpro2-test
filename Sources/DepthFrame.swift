import CoreML
import CoreVideo
import Foundation
import Metal

/// One depth result together with the camera image it came from, both at the model's input size.
final class DepthFrame: @unchecked Sendable {
    let resolution: ModelResolution
    /// The camera image as the model saw it (BGRA).
    let color: MTLTexture
    /// The model output, `inverse_depth`, which Core ML writes in place through `predictionOptions`.
    let inverseDepth: MTLTexture
    let predictionOptions = MLPredictionOptions()
    /// Depth in meters is `metricScale / inverse_depth`.
    var metricScale: Float = 0

    /// How many renders hold this frame; guarded by the FrameExchange lock.
    fileprivate var readers = 0

    init(gpu: GPUContext, resolution: ModelResolution) throws {
        let (width, height) = (resolution.width, resolution.height)
        self.resolution = resolution
        color = try gpu.makePrivateTexture(.bgra8Unorm, width: width, height: height)
        let output = try makeHalfFloatBuffer(width: width, height: height)
        inverseDepth = try gpu.makeTexture(sharing: output, format: .r16Float, usage: .shaderRead)
        let backing = MLMultiArray(pixelBuffer: output, shape: [1, height, width].map { NSNumber(value: $0) })
        predictionOptions.outputBackings = ["inverse_depth": backing]
    }
}

/// Hands depth frames from the pipeline to the renderer without copying: the pipeline writes only to frames that
/// are neither the latest one nor being drawn.
final class FrameExchange: @unchecked Sendable {
    private let lock = NSLock()
    private var latest: DepthFrame?

    /// A frame among `frames` that the pipeline may overwrite, or nil when the renderer holds all of them.
    func writable(among frames: [DepthFrame]) -> DepthFrame? {
        lock.withLock { frames.first { $0 !== latest && $0.readers == 0 } }
    }

    func publish(_ frame: DepthFrame) {
        lock.withLock { latest = frame }
    }

    func clear() {
        lock.withLock { latest = nil }
    }

    /// The latest frame, held until `release`.
    func acquireLatest() -> DepthFrame? {
        lock.withLock {
            latest?.readers += 1
            return latest
        }
    }

    func release(_ frame: DepthFrame) {
        lock.withLock { frame.readers -= 1 }
    }
}
