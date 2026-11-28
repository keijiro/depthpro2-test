@preconcurrency import AVFoundation
import Observation

/// The app's state: the source and input size choices, the depth range, and what the pipeline reports.
@MainActor
@Observable
final class AppModel {
    static let depthLimit = 10.0
    static let minimumDepthSpan = 0.1
    static let nearRange = 0...(depthLimit - minimumDepthSpan)
    static let farRange = minimumDepthSpan...depthLimit
    static let fovRange = 30.0...120.0

    private(set) var cameras: [CameraInfo] = []
    /// The video file opened last, which the source menu offers next to the cameras.
    private(set) var video: URL?
    private(set) var status: PipelineStatus?
    private(set) var message: String?

    var source: InputSource? {
        didSet {
            guard source != oldValue else { return }
            switch source {
            case .camera(let id):
                defaults.set(id, forKey: "cameraID")
                defaults.set(false, forKey: "videoSelected")
            case .video:
                defaults.set(true, forKey: "videoSelected")
            case nil:
                break
            }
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
    private var cameraAccess = false
    /// Set once the cameras are listed, so that choosing the first one does not configure the pipeline twice.
    private var running = false

    init() {
        defaults.register(defaults: [
            "resolution": ModelResolution.standard.functionName,
            "nearDepth": 0.3, "farDepth": 3.0, "fallbackFOV": 70.0,
        ])
        let video = Self.restoreVideo(defaults)
        self.video = video
        if defaults.bool(forKey: "videoSelected"), let video {
            source = .video(video)
        } else {
            source = defaults.string(forKey: "cameraID").map(InputSource.camera)
        }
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

    /// Asks for camera access, then starts the pipeline on the remembered input, or else on the system's preferred
    /// camera. A video plays without camera access.
    func start() async {
        guard let pipeline, !startRequested else { return }
        startRequested = true

        Task { [weak self] in
            for await event in pipeline.events {
                guard let self else { return }
                switch event {
                case .message(let text): message = text
                case .status(let newStatus): status = newStatus
                }
            }
        }
        cameraAccess = await AVCaptureDevice.requestAccess(for: .video)
        if cameraAccess {
            for name in [AVCaptureDevice.wasConnectedNotification, AVCaptureDevice.wasDisconnectedNotification] {
                Task { [weak self] in
                    for await _ in NotificationCenter.default.notifications(named: name).map({ _ in () }) {
                        self?.refreshCameras()
                    }
                }
            }
        }
        refreshCameras()
        running = true
        reconfigure()
    }

    /// Plays a video file picked in the open panel, and remembers it for the next launch.
    func openVideo(_ url: URL) {
        // The panel grants access to the file; hold it while the file is the one offered.
        let previous = video
        _ = url.startAccessingSecurityScopedResource()
        video = url
        previous?.stopAccessingSecurityScopedResource()
        if let bookmark = try? url.bookmarkData(options: .withSecurityScope) {
            defaults.set(bookmark, forKey: "videoBookmark")
        } else {
            defaults.removeObject(forKey: "videoBookmark")
        }
        if source == .video(url) { reconfigure() } else { source = .video(url) }
    }

    /// The video file opened last, with access to it started, or nil if it is gone.
    private static func restoreVideo(_ defaults: UserDefaults) -> URL? {
        guard let bookmark = defaults.data(forKey: "videoBookmark") else { return nil }
        var stale = false
        guard let url = try? URL(
                  resolvingBookmarkData: bookmark, options: .withSecurityScope, bookmarkDataIsStale: &stale),
              url.startAccessingSecurityScopedResource()
        else {
            defaults.removeObject(forKey: "videoBookmark")
            return nil
        }
        if stale, let renewed = try? url.bookmarkData(options: .withSecurityScope) {
            defaults.set(renewed, forKey: "videoBookmark")
        }
        return url
    }

    /// Lists the cameras, and moves to the preferred one when the current camera is gone. Leaves a video alone.
    private func refreshCameras() {
        if cameraAccess {
            let devices = AVCaptureDevice.DiscoverySession(
                deviceTypes: [.builtInWideAngleCamera, .external], mediaType: .video, position: .unspecified
            ).devices
            cameras = devices.map { CameraInfo(id: $0.uniqueID, name: $0.localizedName) }
        }
        switch source {
        case .video: return
        case .camera(let id) where cameras.contains(where: { $0.id == id }): return
        default: break
        }
        let preferred = AVCaptureDevice.systemPreferredCamera?.uniqueID
        source = (cameras.first { $0.id == preferred } ?? cameras.first).map { .camera($0.id) }
        if source == nil {
            message = cameraAccess
                ? "No camera is connected. Open a video file to play it instead."
                : "Camera access is denied. Allow it in System Settings › Privacy & Security › Camera, "
                    + "or open a video file."
        }
    }

    private func reconfigure() {
        guard running, let pipeline, let source else { return }
        status = nil
        pipeline.configure(source: source, resolution: resolution)
    }
}
