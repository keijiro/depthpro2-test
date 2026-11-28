@preconcurrency import AVFoundation
import CoreML
import QuartzCore
import Synchronization

struct CameraInfo: Identifiable, Hashable, Sendable {
    let id: String
    let name: String
}

/// Where the focal length that converts the model output to meters comes from.
enum FocalSource: Sendable {
    /// The camera reports it with each frame (the Mac's built-in camera does).
    case camera
    /// The camera does not report it, so it comes from the field of view set in the app.
    case fieldOfView
}

struct PipelineStatus: Sendable, Equatable {
    var cameraName = ""
    var cameraWidth = 0
    var cameraHeight = 0
    var resolution = ModelResolution.standard
    /// Preprocessing and prediction of one frame, in seconds, smoothed.
    var processingTime = 0.0
    /// Depth frames per second.
    var frameRate = 0.0
    /// In pixels of the camera frame.
    var focalLength = 0.0
    var focalSource = FocalSource.camera
    /// The camera's horizontal field of view in degrees, from the focal length.
    var horizontalFOV: Double {
        cameraWidth > 0 && focalLength > 0 ? 2 * atan(0.5 * Double(cameraWidth) / focalLength) * 180 / .pi : 0
    }
}

enum PipelineEvent: Sendable {
    /// A message to show over the view, or nil to hide it.
    case message(String?)
    case status(PipelineStatus)
}

/// Captures a camera and runs Depth Pro 2 S on its frames as fast as it can, dropping the frames it has no time for.
///
/// Configuration and frame processing all run on one serial queue, which owns the capture session and the model.
final class DepthPipeline: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private static let frameRate = 30.0
    private static let statusInterval = 0.5
    /// Undocumented attachment: the Mac's built-in camera sets it to its focal length in pixels of the frame.
    private static let focalLengthKey = "CinematicFramingVirtualCameraFocalLength" as CFString

    let exchange = FrameExchange()
    let events: AsyncStream<PipelineEvent>

    private let gpu: GPUContext
    private let modelURL: URL
    private let queue = DispatchQueue(label: "DepthPipeline", qos: .userInteractive)
    private let continuation: AsyncStream<PipelineEvent>.Continuation
    private let fallbackFOV: Mutex<Double>

    // Owned by `queue`.
    private var session: AVCaptureSession?
    private var output: AVCaptureVideoDataOutput?
    private var cameraName = ""
    private var estimator: DepthEstimator?
    private var reportedFocalLength: Double?
    private var awaitingFirstFrame = false
    private var processingTime = 0.0
    private var framesSinceStatus = 0
    private var lastStatusTime = 0.0

    init(gpu: GPUContext, modelURL: URL, fallbackFOV: Double) {
        self.gpu = gpu
        self.modelURL = modelURL
        self.fallbackFOV = Mutex(fallbackFOV)
        (events, continuation) = AsyncStream.makeStream(of: PipelineEvent.self, bufferingPolicy: .bufferingNewest(8))
        super.init()
        // Center Stage would reframe the picture as it goes, changing the field of view under the model.
        AVCaptureDevice.centerStageControlMode = .app
        AVCaptureDevice.isCenterStageEnabled = false
    }

    /// The horizontal field of view in degrees to assume for a camera that reports no focal length.
    func setFallbackFOV(_ degrees: Double) {
        fallbackFOV.withLock { $0 = degrees }
    }

    /// Switches to `cameraID` at `resolution`, loading the model function for it when the size changes.
    func configure(cameraID: String, resolution: ModelResolution) {
        queue.async { [self] in
            stopSession()
            do {
                if let estimator, estimator.resolution == resolution {
                    estimator.reset()  // another camera is another video
                } else {
                    // Let go of the old size before loading the new one, so that only one is in memory.
                    estimator = nil
                    exchange.clear()
                    continuation.yield(.message("Loading Depth Pro 2 S (\(resolution.label))…"))
                    estimator = try DepthEstimator(gpu: gpu, resolution: resolution, modelURL: modelURL)
                }
                continuation.yield(.message("Starting the camera…"))
                try startSession(cameraID: cameraID, resolution: resolution)
            } catch {
                continuation.yield(.message(error.localizedDescription))
            }
        }
    }

    // MARK: - Capture session

    private func stopSession() {
        session?.stopRunning()
        session = nil
        output = nil
    }

    private func startSession(cameraID: String, resolution: ModelResolution) throws {
        guard let device = AVCaptureDevice(uniqueID: cameraID) else {
            throw AppError("The camera is not connected.")
        }
        guard let (format, frameDuration) = Self.captureFormat(of: device, covering: resolution) else {
            throw AppError("\(device.localizedName) has no video format.")
        }

        let session = AVCaptureSession()
        let input = try AVCaptureDeviceInput(device: device)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        session.beginConfiguration()
        guard session.canAddInput(input), session.canAddOutput(output) else {
            session.commitConfiguration()
            throw AppError("Cannot capture from \(device.localizedName).")
        }
        session.addInput(input)
        session.addOutput(output)
        session.commitConfiguration()

        self.session = session
        self.output = output
        cameraName = device.localizedName
        reportedFocalLength = nil
        awaitingFirstFrame = true
        processingTime = 0
        framesSinceStatus = 0
        lastStatusTime = CACurrentMediaTime()
        session.startRunning()

        // On macOS, startRunning resets the device to the session preset's format, so set the format afterward.
        // Failing that, the camera keeps the preset's format, which the preprocessing scales all the same.
        if (try? device.lockForConfiguration()) != nil {
            device.activeFormat = format
            device.activeVideoMinFrameDuration = frameDuration
            device.activeVideoMaxFrameDuration = frameDuration
            device.unlockForConfiguration()
        }
    }

    /// The format to capture with: the smallest that covers the model input at 30 fps, of the closest aspect ratio.
    /// Without one, the largest, which the preprocessing scales up.
    private static func captureFormat(of device: AVCaptureDevice, covering resolution: ModelResolution)
        -> (AVCaptureDevice.Format, CMTime)?
    {
        let target = CMTime(value: 1, timescale: CMTimeScale(frameRate))
        let candidates = device.formats.compactMap { format -> (format: AVCaptureDevice.Format, duration: CMTime,
            fast: Bool, covers: Bool, mismatch: Double, area: Int32)? in
            let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            guard size.width > 0, size.height > 0,
                  let range = format.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate })
            else { return nil }
            let duration = CMTimeMaximum(range.minFrameDuration, CMTimeMinimum(target, range.maxFrameDuration))
            return (
                format, duration,
                fast: range.maxFrameRate >= frameRate - 0.5,
                covers: Int(size.width) >= resolution.width && Int(size.height) >= resolution.height,
                mismatch: abs(Double(size.width) / Double(size.height) - resolution.aspect),
                area: size.width * size.height)
        }
        let best = candidates.filter { $0.fast && $0.covers }.min { ($0.mismatch, $0.area) < ($1.mismatch, $1.area) }
            ?? candidates.max { ($0.fast ? 1 : 0, $0.area) < ($1.fast ? 1 : 0, $1.area) }
        return best.map { ($0.format, $0.duration) }
    }

    // MARK: - Frames

    func captureOutput(
        _ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection
    ) {
        // Frames of a session that was just stopped may still be queued.
        guard output === self.output, let estimator, let image = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }
        let (width, height) = (CVPixelBufferGetWidth(image), CVPixelBufferGetHeight(image))

        // The built-in camera reports its focal length on all frames but the first: keep the last one it reported.
        if let focal = Self.focalLength(of: sampleBuffer) { reportedFocalLength = focal }
        let focalLength: Double
        let focalSource: FocalSource
        if let reportedFocalLength {
            (focalLength, focalSource) = (reportedFocalLength, .camera)
        } else {
            let fov = fallbackFOV.withLock { $0 }
            (focalLength, focalSource) = (0.5 * Double(width) / tan(fov * .pi / 360), .fieldOfView)
        }

        let start = CACurrentMediaTime()
        let frame: DepthFrame
        do {
            guard let writable = try estimator.process(image, exchange: exchange) else { return }
            frame = writable
        } catch {
            continuation.yield(.message("Depth estimation failed: \(error.localizedDescription)"))
            return
        }
        let end = CACurrentMediaTime()

        // inverse_depth is normalized by the focal length: meters = f / (W × inverse_depth), with f in pixels of the
        // W-wide input. Scaling the frame scales f; cropping keeps it.
        let inputFocalLength = focalLength * estimator.fillScale(cameraWidth: width, cameraHeight: height)
        frame.metricScale = Float(inputFocalLength / Double(estimator.resolution.width))
        exchange.publish(frame)

        // The first prediction compiles the model for the GPU, and the built-in camera reports no focal length on its
        // first frame, so the statistics start from the second frame.
        if awaitingFirstFrame {
            awaitingFirstFrame = false
            lastStatusTime = end
            continuation.yield(.message(nil))
            return
        }
        processingTime = processingTime == 0 ? end - start : processingTime + 0.1 * (end - start - processingTime)
        framesSinceStatus += 1
        if end - lastStatusTime >= Self.statusInterval {
            continuation.yield(.status(PipelineStatus(
                cameraName: cameraName, cameraWidth: width, cameraHeight: height, resolution: estimator.resolution,
                processingTime: processingTime, frameRate: Double(framesSinceStatus) / (end - lastStatusTime),
                focalLength: focalLength, focalSource: focalSource)))
            framesSinceStatus = 0
            lastStatusTime = end
        }
    }

    private static func focalLength(of sampleBuffer: CMSampleBuffer) -> Double? {
        let value = CMGetAttachment(sampleBuffer, key: focalLengthKey, attachmentModeOut: nil)
        let focal = (value as? NSNumber)?.doubleValue ?? (value as? String).flatMap(Double.init)
        return focal.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
    }
}
