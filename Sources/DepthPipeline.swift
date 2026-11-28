@preconcurrency import AVFoundation
import CoreML
import QuartzCore
import Synchronization

struct CameraInfo: Identifiable, Hashable, Sendable {
    let id: String
    let name: String
}

/// What the pipeline runs the model on.
enum InputSource: Hashable, Sendable {
    /// A camera, by unique ID.
    case camera(String)
    /// A video file, which plays in a loop.
    case video(URL)
}

/// Where the focal length that converts the model output to meters comes from.
enum FocalSource: Sendable {
    /// The camera reports it with each frame (the Mac's built-in camera does).
    case camera
    /// The camera or the video does not report it, so it comes from the field of view set in the app.
    case fieldOfView
}

struct PipelineStatus: Sendable, Equatable {
    var sourceName = ""
    var sourceWidth = 0
    var sourceHeight = 0
    var resolution = ModelResolution.standard
    /// Preprocessing and prediction of one frame, in seconds, smoothed.
    var processingTime = 0.0
    /// Depth frames per second.
    var frameRate = 0.0
    /// In pixels of the source frame.
    var focalLength = 0.0
    var focalSource = FocalSource.camera
    /// The source's horizontal field of view in degrees, from the focal length.
    var horizontalFOV: Double {
        sourceWidth > 0 && focalLength > 0 ? 2 * atan(0.5 * Double(sourceWidth) / focalLength) * 180 / .pi : 0
    }
}

enum PipelineEvent: Sendable {
    /// A message to show over the view, or nil to hide it.
    case message(String?)
    case status(PipelineStatus)
}

/// Runs Depth Pro 2 S on the frames of a camera or a video file.
///
/// A camera runs as fast as the model can, dropping the frames it has no time for. A video plays at its own frame rate,
/// or slower when the model cannot keep up, but never skips a frame. Configuration and frame processing all run on one
/// serial queue, which owns the capture session, the video reader and the model.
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
    private var video: VideoReader?
    /// The video frame that waits until it is due.
    private var pendingFrame: CVPixelBuffer?
    /// The host time at which the video was at a time in seconds: the clock the video plays by.
    private var videoClock: (hostTime: Double, videoTime: Double)?
    /// Counts the inputs started, so that the work of an input that has stopped since can tell.
    private var inputGeneration = 0
    private var sourceName = ""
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

    /// Switches to `source` at `resolution`, loading the model function for it when the size changes.
    func configure(source: InputSource, resolution: ModelResolution) {
        queue.async { [self] in
            stopInput()
            do {
                if let estimator, estimator.resolution == resolution {
                    estimator.reset()  // another input is another video
                } else {
                    // Let go of the old size before loading the new one, so that only one is in memory.
                    estimator = nil
                    exchange.clear()
                    continuation.yield(.message("Loading Depth Pro 2 S (\(resolution.label))…"))
                    estimator = try DepthEstimator(gpu: gpu, resolution: resolution, modelURL: modelURL)
                }
                switch source {
                case .camera(let cameraID):
                    continuation.yield(.message("Starting the camera…"))
                    try startSession(cameraID: cameraID, resolution: resolution)
                case .video(let url):
                    continuation.yield(.message("Opening \(url.lastPathComponent)…"))
                    openVideo(url)
                }
            } catch {
                continuation.yield(.message(error.localizedDescription))
            }
        }
    }

    private func stopInput() {
        inputGeneration += 1
        session?.stopRunning()
        session = nil
        output = nil
        video = nil
        pendingFrame = nil
    }

    private func beginInput(named name: String) {
        sourceName = name
        reportedFocalLength = nil
        awaitingFirstFrame = true
        processingTime = 0
        framesSinceStatus = 0
        lastStatusTime = CACurrentMediaTime()
    }

    // MARK: - Capture session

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
        beginInput(named: device.localizedName)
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

    func captureOutput(
        _ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection
    ) {
        // Frames of a session that was just stopped may still be queued.
        guard output === self.output, let image = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        // The built-in camera reports its focal length on all frames but the first: keep the last one it reported.
        if let focal = Self.focalLength(of: sampleBuffer) { reportedFocalLength = focal }
        process(image)
    }

    private static func focalLength(of sampleBuffer: CMSampleBuffer) -> Double? {
        let value = CMGetAttachment(sampleBuffer, key: focalLengthKey, attachmentModeOut: nil)
        let focal = (value as? NSNumber)?.doubleValue ?? (value as? String).flatMap(Double.init)
        return focal.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
    }

    // MARK: - Video file

    /// Opens `url` off the queue, then plays it unless another input has started in the meantime.
    private func openVideo(_ url: URL) {
        let generation = inputGeneration
        Task { [self] in
            do {
                let video = try await VideoReader(url: url)
                queue.async { [self] in
                    guard generation == inputGeneration else { return }
                    self.video = video
                    videoClock = nil
                    beginInput(named: video.name)
                    playNextFrame(generation)
                }
            } catch {
                let text = "Cannot open \(url.lastPathComponent): \(error.localizedDescription)"
                queue.async { [self] in
                    if generation == inputGeneration { continuation.yield(.message(text)) }
                }
            }
        }
    }

    /// Reads the next frame of the video and processes it when it is due, then goes on to the one after.
    ///
    /// The model attends to the frames before, so it gets all of them, in order: when it falls behind, the clock waits
    /// for it, slowing the video down instead of skipping frames.
    private func playNextFrame(_ generation: Int) {
        guard generation == inputGeneration, let video else { return }
        let frame: (image: CVPixelBuffer, time: Double)
        do {
            if let next = try video.nextFrame() {
                frame = next
            } else {
                // Loop. The jump back to the start is a cut, so the model starts a new video too.
                try video.rewind()
                estimator?.reset()
                videoClock = nil
                guard let first = try video.nextFrame() else { throw AppError("The video has no frames.") }
                frame = first
            }
        } catch {
            continuation.yield(.message("Cannot read \(video.name): \(error.localizedDescription)"))
            return
        }

        let now = CACurrentMediaTime()
        var clock = videoClock ?? (now, frame.time)
        if clock.hostTime + frame.time - clock.videoTime < now { clock = (now, frame.time) }
        videoClock = clock
        let delay = clock.hostTime + frame.time - clock.videoTime - now
        pendingFrame = frame.image
        queue.asyncAfter(deadline: .now() + delay) { [self] in
            guard generation == inputGeneration, let image = pendingFrame else { return }
            pendingFrame = nil
            process(image)
            playNextFrame(generation)
        }
    }

    // MARK: - Frames

    /// Estimates the depth of one frame of the input and hands it to the renderer.
    private func process(_ image: CVPixelBuffer) {
        guard let estimator else { return }
        let (width, height) = (CVPixelBufferGetWidth(image), CVPixelBufferGetHeight(image))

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
                sourceName: sourceName, sourceWidth: width, sourceHeight: height, resolution: estimator.resolution,
                processingTime: processingTime, frameRate: Double(framesSinceStatus) / (end - lastStatusTime),
                focalLength: focalLength, focalSource: focalSource)))
            framesSinceStatus = 0
            lastStatusTime = end
        }
    }
}
