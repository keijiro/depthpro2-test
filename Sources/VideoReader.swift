@preconcurrency import AVFoundation

/// Decodes the frames of a video file as BGRA, in order, and goes back to the start on request.
///
/// Not thread-safe: the pipeline uses it from its queue.
final class VideoReader: @unchecked Sendable {
    let name: String
    private let asset: AVURLAsset
    private let track: AVAssetTrack
    private var reader: AVAssetReader
    private var output: AVAssetReaderTrackOutput

    init(url: URL) async throws {
        name = url.lastPathComponent
        asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw AppError("\(url.lastPathComponent) has no video track.")
        }
        self.track = track
        (reader, output) = try Self.startReading(asset, track)
    }

    /// The next frame and its time in seconds, or nil at the end of the video.
    func nextFrame() throws -> (image: CVPixelBuffer, time: Double)? {
        while let sample = output.copyNextSampleBuffer() {
            if let image = sample.imageBuffer { return (image, sample.presentationTimeStamp.seconds) }
        }
        if reader.status == .failed { throw reader.error ?? AppError("Cannot decode \(name).") }
        return nil
    }

    /// Goes back to the first frame.
    func rewind() throws {
        reader.cancelReading()
        (reader, output) = try Self.startReading(asset, track)
    }

    private static func startReading(_ asset: AVAsset, _ track: AVAssetTrack) throws
        -> (AVAssetReader, AVAssetReaderTrackOutput)
    {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
        ])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw AppError("Cannot decode the video track.") }
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? AppError("Cannot decode the video track.") }
        return (reader, output)
    }
}
