# 3D Model Builder

A single-file Windows app (`dist/3DModelBuilder.exe`) that turns reference images into a 3D model and exports it as **FBX**. Everything runs locally and offline. Nothing is uploaded anywhere.

## Workflow

1. **Import**: click *Import images…* or drag files onto the left panel. You can use one photo, several photos, or a full reference/turnaround sheet (PNG, JPG, BMP, GIF, TIFF, WEBP; transparent PNGs work best).
2. **Detect & label views**: the app finds each separate drawing on the sheet and outlines it. Give each view a direction (Front, Back, Left, Right, Top, Bottom) or leave it on *Ignore* (use Ignore for perspective shots, close-ups, swatches and text).
   - Drag on the image to add a view the detector missed. Click a box to select it and drag to move it. Press <kbd>Del</kbd> to remove it.
   - Each view card previews the silhouette the app will use. If the mask is wrong, adjust its *Mask* slider.
   - Use *Rotate* / *Mirror* if your sheet draws a view differently from these conventions:
     - **Right** view: the object's front points *left* in the picture.
     - **Left** view: the object's front points *right*.
     - **Top** view: the object's front is at the *bottom* of the picture.
     - **Bottom** view: the object's front is at the *top*.
3. **Build blockout**: builds the fewest polygons that still keep the overall shape (typically 100–300 triangles).
4. **Rebuild with poly limit**: enter a maximum triangle count. The model is rebuilt with more detail and never goes over that number.
   - *Organic rounding* rounds limbs and bodies. Use it for characters and creatures; turn it off for hard-surface objects.
   - *Project texture* paints the reference images onto the model.
   - *Depth* controls thickness when you only have one direction (for example, a single front photo gets "inflated" into a rounded solid).
5. **Export .fbx…**: choose a location. You get `Name.fbx` (binary FBX 7.4, with the texture embedded) plus `Name_texture.png` next to it. *Size (m)* sets the length of the model's longest side. The model stands on the origin, Y-up.

The FBX files have been checked by importing them into Blender. They also open in Unity, Unreal, Maya and 3ds Max through the Autodesk FBX SDK.

## How it works

| Stage | Method |
|---|---|
| View detection | Estimate the background colour, threshold the foreground, use morphological opening to remove text and frame lines, use closing to merge parts, then find connected components and filter them |
| Silhouettes | Per view: local background from the crop border, adaptive threshold, keep the dominant components, fill holes |
| Alignment | Each orthographic view is matched to the shared model bounding box. Scale is passed between views through the axes they share (e.g. Front and Side share height) |
| Shape | Visual hull: the maximum of the views' 2D signed distance fields, extruded along each camera axis. With one direction (or *Organic*), a union-of-spheres inflation of the silhouette is added |
| Meshing | Surface nets on the signed-distance grid. Grid resolution is chosen from the polygon budget |
| Simplification | Quadric-error edge collapse with manifold (link-condition) and face-flip checks, run down to the triangle cap (or to an error tolerance for the blockout) |
| Texture | Each triangle is projected into the view that faces it best. The views are packed into an atlas, with the background pushed out from the silhouettes |
| Export | Hand-written binary FBX 7.4 writer: geometry, normals, UVs, material, embedded texture |

Limits: like any silhouette method, it cannot recover concavities that no view shows (e.g. the inside of a helmet or a cup). Views should be orthographic (front/side/top). Perspective 3/4 shots should be left on *Ignore*.

## Building

You need Go 1.24 or newer. On any OS, run:

```
./build.sh          # -> dist/3DModelBuilder.exe
go test ./...       # core pipeline tests
```

The Windows build shows the UI in a native window using Microsoft Edge WebView2, which is built into Windows 10 and 11. If WebView2 is missing, the app opens in your default browser instead, still fully local.
On Linux/macOS, `go run .` starts the same UI in a browser for development. `go run ./cmd/devtool -in sheet.png -out outdir -views 0:front,1:right -max 5000` runs the pipeline from the command line.

Third-party: three.js (MIT, bundled in `app/web/vendor`), jchv/go-webview2 (MIT), golang.org/x/image and x/sys (BSD).
