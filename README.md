# 3D Model Builder

A single-file Windows app (`dist/3DModelBuilder.exe`) that reconstructs a 3D model from reference images and exports it as **FBX**. It runs fully offline: it has no network access and nothing is uploaded. The depth-estimation network is built into the exe and runs on the CPU.

## Workflow

1. **Import** one photo, several photos, or a full reference/turnaround sheet. Formats: PNG, JPG, BMP, GIF, TIFF, WEBP; transparent PNGs work best.
2. **Label views.** The app finds every separate drawing on the sheet. Give each one a direction, or leave it on *Ignore* (use Ignore for perspective shots, close-ups, swatches and text). The dropdown shows which way the object must face:
   - **Front**: the object faces you. **Back**: it faces away.
   - **Right side**: the object's own right side, so it faces → in the picture.
   - **Left side**: it faces ← in the picture.
   - **Top**: the object's front is at the bottom of the picture. **Bottom**: its front is at the top.

   Use *Rotate* / *Mirror* for views drawn differently. To add a missed view, drag a box on the image. To move a box, click and drag it. <kbd>Del</kbd> removes the selected box. Each card previews the silhouette the app will use. Depth analysis of a labelled view starts in the background straight away.
3. **Build blockout**: only the primary forms, with the fewest polygons that keep them (e.g. about 450 triangles for a T-posed figure).
4. **Rebuild with poly limit**: the polygon limit is a *modelling budget*. The model is always reconstructed first as a dense, detailed surface (hundreds of thousands to millions of triangles). Quadric-error simplification then spends the budget where it buys the most accuracy: silhouettes, recesses, sharp edges and curvature. A higher limit keeps finer detail and rounder curves. A lower limit keeps the most important forms. The result never exceeds the limit.
5. **Export .fbx…** writes a binary FBX 7.4 file with geometry, smoothing normals and a neutral material, Y-up, standing on the origin. *Size (m)* sets the longest side.

### Options
- **Shape**: how cross-sections between your views are formed.
  - *Hard-surface*: crisp silhouette intersection.
  - *Rounded*: softened sections.
  - *Organic / character*: elliptical sections plus round limbs.
  - *Auto*: picks one from the silhouettes.
- **Model detail from depth** carves recesses, panels, vents and relief into the model from each view's depth map. The depth is calibrated against the other views, so its scale comes from your references (see below).
- **Detail strength** scales that carving.
- **Thickness (1 view)**: when only one direction exists (e.g. a single front photo), the silhouette is inflated into a solid of this relative thickness.

## How it works

| Stage | Method |
|---|---|
| View detection | Estimate the background colour and threshold the foreground. Opening removes text and frame lines, speck removal follows, closing merges parts. Connected components are then filtered (frames, banners and gutters are rejected) |
| Silhouettes | Per view: local background from the crop border, adaptive threshold, keep the dominant components. Enclosed background-coloured regions are kept as *candidate holes* |
| Alignment | Each orthographic view is matched to a shared bounding box, and scale passes between views through the axes they share |
| Primary volume | Views looking along the same axis (front+back, left+right) are blended into a consensus silhouette, which makes the result robust to slightly inconsistent drawings. The silhouette hull is shaped by **rounded cross-sections built from every pair of view directions** (front×side, front×top, side×top), using the views' medial-axis inflation profiles. *Organic* also limits thickness to local limb width |
| Depth | Depth Anything V2 Small (ViT-S/14 + DPT), implemented in pure Go and checked against ONNX Runtime (max error 8e-5 for fp32 weights, 0.3% for the embedded fp16 weights) |
| Depth calibration | The network's depth has an unknown scale and offset. In each slice of a view, the closest visible point must lie on the other views' silhouette edge, so a robust line fit against those profile points gives the true scale. A confidence score (how much of the profile the depth explains) attenuates unreliable maps |
| Detail carving | The calibrated surface carves the hull (the hull is an upper bound, so carving only removes material). Carving is limited to surfaces facing the camera within about 60° and smoothed. A per-ray occupancy guard ensures **no view's silhouette ever changes**, so thin parts like handles and limbs survive. Depth also decides whether a candidate hole is a real opening (background seen through it) or a dark part of the object |
| Meshing | Marching tetrahedra on a Freudenthal subdivision: watertight and 2-manifold by construction |
| Budget | Quadric edge-collapse simplification with manifold (link-condition) and flip/sliver guards. If thin tunnels cannot fit the budget, it falls back to coarser sources so the limit always holds |
| Export | Hand-written binary FBX 7.4 writer, verified by importing into Blender |

Limits: hidden concavities that no view sees (e.g. the inside of a helmet or cup) can't be recovered. Views must be orthographic, so leave perspective 3/4 shots on *Ignore*. Depth estimation is weakest on flat-lit renders. When its confidence is low, the app relies on the silhouettes and rounded sections.

## Building

You need Go 1.24 or newer. On any OS, run:

```
./build.sh          # -> dist/3DModelBuilder.exe
go test ./...       # pipeline tests
```

The Windows build shows its UI in a native window using Microsoft Edge WebView2, which is built into Windows 10 and 11. If WebView2 is missing, it falls back to the default browser, still fully local. On Linux/macOS, `go run .` serves the same UI to a browser for development.

`go run ./cmd/devtool -in sheet.png -out outdir -views 0:front,1:right,2:back -max 20000 -depth [-truth model.obj]` runs the pipeline from the command line. With `-truth` it also reports the surface error against a reference mesh.

### Third-party
- Depth Anything V2 Small weights: Apache-2.0 (`core/depth/model/MODEL_LICENSE.txt`). Repack with `go run ./cmd/packmodel`.
- three.js (MIT), jchv/go-webview2 (MIT), golang.org/x/image and x/sys (BSD).
