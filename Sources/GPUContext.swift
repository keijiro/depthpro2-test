import CoreVideo
import Foundation
import Metal

struct AppError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// The Metal device, queue and shaders that the preprocessing and the renderer share.
final class GPUContext: @unchecked Sendable {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    private let textureCache: CVMetalTextureCache

    /// `libraryURL` is for tools that load the shaders from a .metallib file; the app uses its default library.
    init(libraryURL: URL? = nil) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw AppError("Metal is not available on this Mac.")
        }
        self.device = device
        self.queue = queue
        library = try libraryURL.map { try device.makeLibrary(URL: $0) } ?? device.makeDefaultLibrary(bundle: .main)
        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache) == kCVReturnSuccess,
              let cache
        else { throw AppError("Cannot create a Metal texture cache.") }
        textureCache = cache
    }

    func makeComputePipeline(_ name: String) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw AppError("Missing Metal function \(name).")
        }
        return try device.makeComputePipelineState(function: function)
    }

    func makeRenderPipeline(vertex: String, fragment: String, pixelFormat: MTLPixelFormat) throws
        -> MTLRenderPipelineState
    {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: vertex)
        descriptor.fragmentFunction = library.makeFunction(name: fragment)
        descriptor.colorAttachments[0].pixelFormat = pixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    func makePrivateTexture(_ format: MTLPixelFormat, width: Int, height: Int) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead, .shaderWrite]
        descriptor.storageMode = .private
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw AppError("Cannot allocate a \(width)×\(height) texture.")
        }
        return texture
    }

    /// A texture over the IOSurface of `buffer`, so that Core ML and Metal work on the same memory.
    func makeTexture(sharing buffer: CVPixelBuffer, format: MTLPixelFormat, usage: MTLTextureUsage) throws
        -> MTLTexture
    {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer),
            mipmapped: false)
        descriptor.usage = usage
        guard let surface = CVPixelBufferGetIOSurface(buffer)?.takeUnretainedValue(),
              let texture = device.makeTexture(descriptor: descriptor, iosurface: surface, plane: 0)
        else { throw AppError("The pixel buffer is not backed by an IOSurface.") }
        return texture
    }

    /// Wraps a BGRA camera frame as a texture. The returned CVMetalTexture must stay alive while the GPU reads it.
    func makeCameraTexture(_ buffer: CVPixelBuffer) throws -> (owner: CVMetalTexture, texture: MTLTexture) {
        var owner: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, textureCache, buffer, nil, .bgra8Unorm,
            CVPixelBufferGetWidth(buffer), CVPixelBufferGetHeight(buffer), 0, &owner)
        guard let owner, let texture = CVMetalTextureGetTexture(owner) else {
            throw AppError("Cannot wrap the camera frame as a texture.")
        }
        return (owner, texture)
    }

    func flushTextureCache() { CVMetalTextureCacheFlush(textureCache, 0) }
}

/// An IOSurface-backed one-channel float16 pixel buffer: the layout Core ML reads and writes in place.
func makeHalfFloatBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
    let attributes: [CFString: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey: [String: Any](),
        kCVPixelBufferMetalCompatibilityKey: true,
    ]
    var buffer: CVPixelBuffer?
    let status = CVPixelBufferCreate(
        kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half, attributes as CFDictionary,
        &buffer)
    guard status == kCVReturnSuccess, let buffer else {
        throw AppError("Cannot allocate a \(width)×\(height) half-float buffer (\(status)).")
    }
    return buffer
}
