import MetalKit
import SwiftUI

/// Must match DepthUniforms in Shaders.metal.
private struct DepthUniforms {
    var metricScale: Float
    var nearDepth: Float
    var farDepth: Float
}

/// Draws the latest depth frame: the camera image on the left half, the depth on the right half.
@MainActor
final class DepthRenderer: NSObject, MTKViewDelegate {
    var nearDepth: Float = 0
    var farDepth: Float = 1

    private let gpu: GPUContext
    private let exchange: FrameExchange
    private let colorPipeline: MTLRenderPipelineState?
    private let depthPipeline: MTLRenderPipelineState?

    init(gpu: GPUContext, exchange: FrameExchange, pixelFormat: MTLPixelFormat) {
        self.gpu = gpu
        self.exchange = exchange
        func pipeline(_ fragment: String) -> MTLRenderPipelineState? {
            do {
                return try gpu.makeRenderPipeline(
                    vertex: "fullscreen_vertex", fragment: fragment, pixelFormat: pixelFormat)
            } catch {
                assertionFailure("Cannot build the \(fragment) pipeline: \(error)")
                return nil
            }
        }
        colorPipeline = pipeline("color_fragment")
        depthPipeline = pipeline("depth_fragment")
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let colorPipeline, let depthPipeline, let pass = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable, let commands = gpu.queue.makeCommandBuffer(),
              let encoder = commands.makeRenderCommandEncoder(descriptor: pass)
        else { return }

        let frame = exchange.acquireLatest()
        if let frame {
            let (width, height) = (view.drawableSize.width / 2, view.drawableSize.height)
            encoder.setViewport(MTLViewport(originX: 0, originY: 0, width: width, height: height, znear: 0, zfar: 1))
            encoder.setRenderPipelineState(colorPipeline)
            encoder.setFragmentTexture(frame.color, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

            encoder.setViewport(
                MTLViewport(originX: width, originY: 0, width: width, height: height, znear: 0, zfar: 1))
            encoder.setRenderPipelineState(depthPipeline)
            encoder.setFragmentTexture(frame.inverseDepth, index: 0)
            var uniforms = DepthUniforms(metricScale: frame.metricScale, nearDepth: nearDepth, farDepth: farDepth)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<DepthUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        encoder.endEncoding()

        commands.present(drawable)
        if let frame {
            let exchange = exchange
            commands.addCompletedHandler { _ in exchange.release(frame) }
        }
        commands.commit()
    }
}

/// The Metal view that shows the camera image and the depth side by side.
struct DepthView: NSViewRepresentable {
    let gpu: GPUContext
    let exchange: FrameExchange
    let nearDepth: Double
    let farDepth: Double

    private static let pixelFormat = MTLPixelFormat.bgra8Unorm

    func makeCoordinator() -> DepthRenderer {
        DepthRenderer(gpu: gpu, exchange: exchange, pixelFormat: Self.pixelFormat)
    }

    func makeNSView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: gpu.device)
        view.colorPixelFormat = Self.pixelFormat
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        view.delegate = context.coordinator
        return view
    }

    func updateNSView(_ view: MTKView, context: Context) {
        context.coordinator.nearDepth = Float(nearDepth)
        context.coordinator.farDepth = Float(farDepth)
    }
}
