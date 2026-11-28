@preconcurrency import AVFoundation
import Observation

/// The app's state: the camera and input size choices, the depth range, and what the pipeline reports.
@MainActor
@Observable
final class AppModel {
    static let depthLimit = 10.0
    static let minimumDepthSpan = 0.1
    static let nearRange = 0...(depthLimit - minimumDepthSpan)
    static let farRange = minimumDepthSpan...depthLimit
    static let fovRange = 30.0...120.0

    private(set) var cameras: [CameraInfo] = []
    private(set) var status: PipelineStatus?
    private(set) var message: String?

    var cameraID: String? {
        didSet {
            guard cameraID != oldValue else { return }
            defaults.set(cameraID, forKey: "cameraID")
            reconfigure()
        }
    }

    var resolution: ModelResolution {
        didSet {
            guard resolution != oldValue else { return }
            defaults.set(resolution.functionName, forKey: "resolution")
            reconfigure()
        }
    }

    /// The depth range in meters that the colormap spans; the sliders keep near below far.
    var nearDepth: Double {
        didSet {
            if farDepth < nearDepth + Self.minimumDepthSpan { farDepth = nearDepth + Self.minimumDepthSpan }
            defaults.set(nearDepth, forKey: "nearDepth")
        }
    }

    var farDepth: Double {
        didSet {
            if nearDepth > farDepth - Self.minimumDepthSpan { nearDepth = farDepth - Self.minimumDepthSpan }
            defaults.set(farDepth, forKey: "farDepth")
        }
    }

    /// The horizontal field of view in degrees to assume for a camera that reports no focal length.
    var fallbackFOV: Double {
        didSet {
            pipeline?.setFallbackFOV(fallbackFOV)
            defaults.set(fallbackFOV, forKey: "fallbackFOV")
        }
    }

    let gpu: GPUContext?
    let pipeline: DepthPipeline?

    private let defaults = UserDefaults.standard
    private var startRequested = false
    /// Set once the cameras are listed, so that choosing the first one does not configure the pipeline twice.
    private var running = false

    init() {
        defaults.register(defaults: [
            "resolution": ModelResolution.standard.functionName,
            "nearDepth": 0.3, "farDepth": 3.0, "fallbackFOV": 70.0,
        ])
        cameraID = defaults.string(forKey: "cameraID")
        let functionName = defaults.string(forKey: "resolution")
        resolution = ModelResolution.all.first { $0.functionName == functionName } ?? .standard
        nearDepth = min(max(defaults.double(forKey: "nearDepth"), Self.nearRange.lowerBound), Self.nearRange.upperBound)
        farDepth = min(max(defaults.double(forKey: "farDepth"), Self.farRange.lowerBound), Self.farRange.upperBound)
        let fov = min(max(defaults.double(forKey: "fallbackFOV"), Self.fovRange.lowerBound), Self.fovRange.upperBound)
        fallbackFOV = fov

        do {
            guard let modelURL = Bundle.main.url(forResource: DepthEstimator.modelName, withExtension: "mlmodelc")
            else { throw AppError("\(DepthEstimator.modelName) is not in the app bundle.") }
            let gpu = try GPUContext()
            self.gpu = gpu
            pipeline = DepthPipeline(gpu: gpu, modelURL: modelURL, fallbackFOV: fov)
        } catch {
            (gpu, pipeline) = (nil, nil)
            message = error.localizedDescription
        }
    }

    /// Asks for camera access, then starts the pipeline on the remembered or the system's preferred camera.
    func start() async {
        guard let pipeline, !startRequested else { return }
        startRequested = true
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            message = "Camera access is denied. Allow it in System Settings › Privacy & Security › Camera."
            return
        }

        Task { [weak self] in
            for await event in pipeline.events {
                guard let self else { return }
                switch event {
                case .message(let text): message = text
                case .status(let newStatus): status = newStatus
                }
            }
        }
        for name in [AVCaptureDevice.wasConnectedNotification, AVCaptureDevice.wasDisconnectedNotification] {
            Task { [weak self] in
                for await _ in NotificationCenter.default.notifications(named: name).map({ _ in () }) {
                    self?.refreshCameras()
                }
            }
        }
        refreshCameras()
        running = true
        reconfigure()
    }

    /// Lists the cameras, and moves to the preferred one when the current one is gone.
    private func refreshCameras() {
        let devices = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external], mediaType: .video, position: .unspecified
        ).devices
        cameras = devices.map { CameraInfo(id: $0.uniqueID, name: $0.localizedName) }
        guard cameraID.map({ id in cameras.contains { $0.id == id } }) != true else { return }
        let preferred = AVCaptureDevice.systemPreferredCamera?.uniqueID
        cameraID = cameras.first { $0.id == preferred }?.id ?? cameras.first?.id
        if cameraID == nil { message = "No camera is connected." }
    }

    private func reconfigure() {
        guard running, let pipeline, let cameraID else { return }
        status = nil
        pipeline.configure(cameraID: cameraID, resolution: resolution)
    }
}
