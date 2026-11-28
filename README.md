# Depth Pro 2 S webcam test

A macOS app that runs the **S** variant of [Depth Pro 2 for Core ML] on a live camera or a video file and shows
the image next to its metric depth. Two sliders set the near and far depth, in meters, that the colormap spans;
the mapping is fixed (linear in meters, red near, blue to black far), so colors keep their meaning from frame to
frame.

[Depth Pro 2 for Core ML]: https://huggingface.co/apple/DepthPro2-coreml

Requires Apple silicon, macOS 15 or later, and Xcode 16 or later.

## Setup

```sh
./Scripts/download-model.sh    # fetches depthpro2-s_w4.mlpackage into Models/
open DepthPro2Test.xcodeproj   # then Run
```

The Xcode project is generated from `project.yml` with [XcodeGen] (`xcodegen generate`). The project signs
the app to run locally; set a development team in Xcode to keep the camera permission across rebuilds.

[XcodeGen]: https://github.com/yonaskolb/XcodeGen

## Controls

- **Source**: the built-in camera, external webcams, Continuity Camera, and the video file opened last.
- **Open Video…** (⌘O): plays a video file in a loop. The app remembers the file and reopens it at the next launch.
- **Input size**: the model function to run, `res_<W>x<H>` (854×480 by default). Switching reloads the model
  for a few seconds.
- **Near / Far**: the depth range of the colormap, 0–10 m. Depth outside the range is clamped to its ends.
- **Camera FOV**: shown only for a camera or a video that reports no focal length (see below).

The status line shows the input name and size, the time to preprocess and predict one frame, the depth frame rate, and
the focal length in use.

## How it works

- `DepthPipeline` captures BGRA frames at 30 fps, choosing the smallest camera format that covers the input
  size, and processes each frame on the capture queue, dropping the frames it has no time for.
- A video file is decoded with `AVAssetReader` (`VideoReader`) into BGRA frames that go through the same steps. It
  plays at its own frame rate but never skips a frame: when the model cannot keep up, the video slows down, so the
  model sees every frame in order. Each loop starts a new model state, since the jump back to the start is a cut.
- `DepthEstimator` scales each frame to cover the input size and crops the center (MPS Lanczos), then a compute
  kernel writes the planar float16 input `frame` (1, 3, H, W) straight into the IOSurface that Core ML reads.
  The model is stateful (a temporal window of 4 frames). A new state starts for each camera or video.
- The output `inverse_depth` (1, H, W) is written by Core ML into an IOSurface that the renderer samples
  directly. Depth in meters is `f_px / (W × inverse_depth)`, where `f_px` is the focal length in pixels of
  the W-wide input.
- The focal length comes from the camera when it reports one: the Mac's built-in camera attaches it to each
  frame (an undocumented attachment that Apple's own demo also reads). Otherwise, and always for a video, the app
  assumes the horizontal field of view set with the **Camera FOV** slider (70° by default). If depth looks too near
  or too far with an external webcam, set its FOV from its spec sheet; for a video, the FOV of the camera that shot
  it.

Measured on a MacBook Pro (M4 Max), built-in camera at 1280×720: about 27 ms per frame at 854×480 (30 fps
camera-limited), and about 13 ms at 640×360. A 3840×2160 video at 25 fps plays in real time at 854×480 (about
27 ms per frame) and 640×360 (about 16 ms), and at about 11 fps at 1280×720 (about 87 ms).

## License

The model weights are under the Apple Machine Learning Research Model license, for research use only
(`Models/LICENSE` after download). The Turbo colormap approximation is Apache-2.0 (Google LLC).
