import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Bindable var model: AppModel
    @State private var choosingVideo = false

    var body: some View {
        VStack(spacing: 0) {
            viewer
            Divider()
            controls.padding()
        }
        .frame(minWidth: 820)
        .task { await model.start() }
        .fileImporter(isPresented: $choosingVideo, allowedContentTypes: [.movie]) { result in
            if case .success(let url) = result { model.openVideo(url) }
        }
    }

    // MARK: - Viewer

    private var viewer: some View {
        ZStack {
            Color.black
            if let gpu = model.gpu, let pipeline = model.pipeline {
                DepthView(
                    gpu: gpu, exchange: pipeline.exchange, nearDepth: model.nearDepth, farDepth: model.farDepth)
            }
            if let message = model.message {
                Text(message)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
                    .padding()
            }
        }
        .aspectRatio(2 * model.resolution.aspect, contentMode: .fit)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.black)
    }

    // MARK: - Controls

    private static let labelWidth = 76.0
    private static let valueWidth = 64.0

    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 20) {
                HStack(spacing: 8) {
                    Picker("Source", selection: $model.source) {
                        ForEach(model.cameras) { Text($0.name).tag(Optional(InputSource.camera($0.id))) }
                        if let video = model.video {
                            if !model.cameras.isEmpty { Divider() }
                            Text(video.lastPathComponent).tag(Optional(InputSource.video(video)))
                        }
                    }
                    .frame(maxWidth: 360)
                    Button("Open Video…") { choosingVideo = true }
                        .keyboardShortcut("o")
                }
                Picker("Input size", selection: $model.resolution) {
                    ForEach(ModelResolution.all) { Text($0.label).tag($0) }
                }
                .fixedSize()
                Spacer()
            }

            sliderRow("Near", value: $model.nearDepth, range: AppModel.nearRange, format: "%.2f m")
            sliderRow("Far", value: $model.farDepth, range: AppModel.farRange, format: "%.2f m")
            colorBar

            if model.status?.focalSource == .fieldOfView {
                sliderRow("Camera FOV", value: $model.fallbackFOV, range: AppModel.fovRange, format: "%.0f°")
                Text(fovNote)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.leading, Self.labelWidth + 8)
            }

            Text(statusLine)
                .font(.callout.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    private func sliderRow(
        _ title: String, value: Binding<Double>, range: ClosedRange<Double>, format: String
    ) -> some View {
        HStack(spacing: 8) {
            Text(title).frame(width: Self.labelWidth, alignment: .leading)
            Slider(value: value, in: range)
            Text(String(format: format, value.wrappedValue))
                .monospacedDigit()
                .frame(width: Self.valueWidth, alignment: .trailing)
        }
    }

    private var colorBar: some View {
        HStack(alignment: .top, spacing: 8) {
            Spacer().frame(width: Self.labelWidth)
            VStack(spacing: 2) {
                RoundedRectangle(cornerRadius: 3)
                    .fill(TurboColormap.nearToFar)
                    .frame(height: 12)
                HStack {
                    Text(String(format: "%.2f m", model.nearDepth))
                    Spacer()
                    Text(String(format: "%.2f m", (model.nearDepth + model.farDepth) / 2))
                    Spacer()
                    Text(String(format: "%.2f m", model.farDepth))
                }
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
            }
            Spacer().frame(width: Self.valueWidth)
        }
    }

    private var fovNote: String {
        if case .video = model.source {
            "This video reports no focal length: set the horizontal field of view of the camera that shot it to get "
                + "depth in meters."
        } else {
            "This camera reports no focal length: set its horizontal field of view to get depth in meters."
        }
    }

    private var statusLine: String {
        guard let status = model.status else { return " " }
        let focal = switch status.focalSource {
        case .camera: "from camera"
        case .fieldOfView: "from FOV setting"
        }
        return [
            "\(status.sourceName) \(status.sourceWidth)×\(status.sourceHeight) → \(status.resolution.label)",
            String(format: "%.1f ms/frame", status.processingTime * 1000),
            String(format: "%.1f fps", status.frameRate),
            String(format: "f = %.0f px, HFOV %.1f° (%@)", status.focalLength, status.horizontalFOV, focal),
        ].joined(separator: "  ·  ")
    }
}
