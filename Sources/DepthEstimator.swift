import CoreML
import CoreVideo
import Foundation
import Metal
import MetalPerformanceShaders

/// One input size of the model, which the package holds as the function `res_<W>x<H>`.
struct ModelResolution: Hashable, Identifiable, Sendable {
    let width: Int
    let height: Int

    var id: String { functionName }
    var functionName: String { "res_\(width)x\(height)" }
    var label: String { "\(width)×\(height)" }
    var aspect: Double { Double(width) / Double(height) }

    /// The functions of depthpro2-s_w4.mlpackage, smallest first.
    static let all = [(640, 360), (854, 480), (896, 512), (1138, 640), (1280, 720)]
        .map { ModelResolution(width: $0.0, height: $0.1) }
    /// The package's default function.
    static let standard = ModelResolution(width: 854, height: 480)
}

/// Runs Depth Pro 2 S on a stream of camera frames at one input size.
///
/// The model is stateful: it keeps the previous frames of its temporal window (4 frames) in an MLState, so the
/// frames must come from one video, in order, and `reset` starts a new one. Not thread-safe: use it from one queue.
final class DepthEstimator {
    static let modelName = "depthpro2-s_w4"
    static let frameCount = 4

    let resolution: ModelResolution
    private let gpu: GPUContext
    private let model: MLModel
    private var state: MLState
    private let features: MLFeatureProvider
    private let inputPlanes: MTLTexture
    private let scaled: MTLTexture
    private let scaler: MPSImageLanczosScale
    private let splitPipeline: MTLComputePipelineState
    private let frames: [DepthFrame]

    /// `modelURL` is the compiled model (.mlmodelc).
    init(gpu: GPUContext, resolution: ModelResolution, modelURL: URL) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndGPU
        configuration.functionName = resolution.functionName
        model = try MLModel(contentsOf: modelURL, configuration: configuration)

        let (width, height) = (resolution.width, resolution.height)
        let expected = [1, 3, height, width]
        let shape = model.modelDescription.inputDescriptionsByName["frame"]?.multiArrayConstraint?.shape
        guard shape?.map(\.intValue) == expected else {
            throw AppError("\(resolution.functionName) takes \(shape ?? []), not the expected \(expected).")
        }

        self.gpu = gpu
        self.resolution = resolution
        state = model.makeState()

        // The input `frame` (1, 3, H, W) lives in a W × 3H half-float surface that the preprocessing writes to.
        let input = try makeHalfFloatBuffer(width: width, height: 3 * height)
        inputPlanes = try gpu.makeTexture(sharing: input, format: .r16Float, usage: .shaderWrite)
        let frame = MLMultiArray(pixelBuffer: input, shape: expected.map { NSNumber(value: $0) })
        features = try MLDictionaryFeatureProvider(dictionary: ["frame": MLFeatureValue(multiArray: frame)])

        scaled = try gpu.makePrivateTexture(.rgba16Float, width: width, height: height)
        scaler = MPSImageLanczosScale(device: gpu.device)
        splitPipeline = try gpu.makeComputePipeline("split_planar")
        frames = try (0..<Self.frameCount).map { _ in try DepthFrame(gpu: gpu, resolution: resolution) }
    }

    /// Starts a new video: drops the earlier frames the model attends to.
    func reset() {
        state = model.makeState()
    }

    /// The factor from camera pixels to input pixels: the frame is scaled to cover the input, then center-cropped.
    func fillScale(cameraWidth: Int, cameraHeight: Int) -> Double {
        max(Double(resolution.width) / Double(cameraWidth), Double(resolution.height) / Double(cameraHeight))
    }

    /// Estimates the depth of `image` (BGRA) into a frame the renderer is not using, or returns nil if there is none.
    func process(_ image: CVPixelBuffer, exchange: FrameExchange) throws -> DepthFrame? {
        guard let frame = exchange.writable(among: frames) else { return nil }
        try preprocess(image, display: frame.color)
        _ = try model.prediction(from: features, using: state, options: frame.predictionOptions)
        return frame
    }

    /// Scales `image` to cover the input size, crops the center, and writes RGB in [0, 1] to the model input.
    private func preprocess(_ image: CVPixelBuffer, display: MTLTexture) throws {
        let (cameraWidth, cameraHeight) = (CVPixelBufferGetWidth(image), CVPixelBufferGetHeight(image))
        let source = try gpu.makeCameraTexture(image)
        guard let commands = gpu.queue.makeCommandBuffer() else {
            throw AppError("Cannot make a Metal command buffer.")
        }

        let scale = fillScale(cameraWidth: cameraWidth, cameraHeight: cameraHeight)
        var transform = MPSScaleTransform(
            scaleX: scale, scaleY: scale,
            translateX: (Double(resolution.width) - Double(cameraWidth) * scale) / 2,
            translateY: (Double(resolution.height) - Double(cameraHeight) * scale) / 2)
        withUnsafePointer(to: &transform) { pointer in
            scaler.scaleTransform = pointer
            scaler.encode(commandBuffer: commands, sourceTexture: source.texture, destinationTexture: scaled)
            scaler.scaleTransform = nil
        }

        guard let encoder = commands.makeComputeCommandEncoder() else {
            throw AppError("Cannot make a Metal compute encoder.")
        }
        encoder.setComputePipelineState(splitPipeline)
        encoder.setTexture(scaled, index: 0)
        encoder.setTexture(inputPlanes, index: 1)
        encoder.setTexture(display, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: resolution.width, height: resolution.height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.endEncoding()

        commands.commit()
        commands.waitUntilCompleted()
        withExtendedLifetime(source.owner) {}
        gpu.flushTextureCache()
        if let error = commands.error { throw error }
    }
}
