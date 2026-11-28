// Package app hosts the local (offline) UI server for 3D Model Builder.
package app

import (
	"bytes"
	"embed"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"log"
	"math"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/cstestcs/3dmodelbuilder/core"
	"github.com/cstestcs/3dmodelbuilder/core/depth"
)

//go:embed web
var webFS embed.FS

// SaveDialog asks the user for a destination path (native dialog). It returns
// "" if the user cancelled. When nil, exports are delivered as downloads.
type SaveDialog func(defaultName string) (string, error)

type imageEntry struct {
	ID    string
	Name  string
	RGB   *core.RGB
	Alpha []uint8
	PNG   []byte
}

type buildEntry struct {
	Mesh *core.Mesh
	Name string
}

// Server holds application state.
type Server struct {
	mu     sync.Mutex
	images map[string]*imageEntry
	builds map[string]*buildEntry
	nextID int
	depths map[string]*depthEntry
	// at most one depth inference at a time (memory), one build at a time
	depthSem  chan struct{}
	buildMu   sync.Mutex
	pmu       sync.Mutex
	progStage string
	progFrac  float64
	Save      SaveDialog
	OnQuit    func()
	lastHit   time.Time
}

func NewServer() *Server {
	return &Server{images: map[string]*imageEntry{}, builds: map[string]*buildEntry{},
		depths: map[string]*depthEntry{}, depthSem: make(chan struct{}, 1)}
}

func (s *Server) newID(prefix string) string {
	s.nextID++
	return fmt.Sprintf("%s%d", prefix, s.nextID)
}

// Listen starts the HTTP server on a random loopback port and returns its URL.
func (s *Server) Listen() (string, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	return s.Serve(ln), nil
}

func (s *Server) Serve(ln net.Listener) string {
	mux := http.NewServeMux()
	sub, _ := fs.Sub(webFS, "web")
	mux.Handle("/", http.FileServer(http.FS(sub)))
	mux.HandleFunc("/api/import", s.handleImport)
	mux.HandleFunc("/api/image", s.handleImage)
	mux.HandleFunc("/api/detect", s.handleDetect)
	mux.HandleFunc("/api/silhouette", s.handleSilhouette)
	mux.HandleFunc("/api/build", s.handleBuild)
	mux.HandleFunc("/api/mesh", s.handleMesh)
	mux.HandleFunc("/api/prepare", s.handlePrepare)
	mux.HandleFunc("/api/progress", s.handleProgress)
	mux.HandleFunc("/api/export", s.handleExport)
	mux.HandleFunc("/api/quit", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(204)
		if s.OnQuit != nil {
			go s.OnQuit()
		}
	})
	srv := &http.Server{Handler: noCache(mux)}
	go srv.Serve(ln)
	return "http://" + ln.Addr().String() + "/"
}

func noCache(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		h.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func httpErr(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

type viewJSON struct {
	X int `json:"x"`
	Y int `json:"y"`
	W int `json:"w"`
	H int `json:"h"`
}

func toViewJSON(v []core.DetectedView) []viewJSON {
	out := make([]viewJSON, len(v))
	for i, d := range v {
		out[i] = viewJSON{d.Rect.X, d.Rect.Y, d.Rect.W, d.Rect.H}
	}
	return out
}

func (s *Server) handleImport(w http.ResponseWriter, r *http.Request) {
	if err := r.ParseMultipartForm(512 << 20); err != nil {
		httpErr(w, 400, "could not read upload: "+err.Error())
		return
	}
	type result struct {
		ID    string     `json:"id"`
		Name  string     `json:"name"`
		W     int        `json:"w"`
		H     int        `json:"h"`
		Views []viewJSON `json:"views"`
		Error string     `json:"error,omitempty"`
	}
	var out []result
	for _, fh := range r.MultipartForm.File["files"] {
		f, err := fh.Open()
		if err != nil {
			out = append(out, result{Name: fh.Filename, Error: err.Error()})
			continue
		}
		data, _ := io.ReadAll(f)
		f.Close()
		img, alpha, err := core.DecodeImage(bytes.NewReader(data))
		if err != nil {
			out = append(out, result{Name: fh.Filename, Error: err.Error()})
			continue
		}
		views := core.DetectViews(img, alpha, 0.5)
		s.mu.Lock()
		id := s.newID("img")
		e := &imageEntry{ID: id, Name: fh.Filename, RGB: img, Alpha: alpha}
		s.images[id] = e
		s.mu.Unlock()
		out = append(out, result{ID: id, Name: fh.Filename, W: img.W, H: img.H, Views: toViewJSON(views)})
	}
	writeJSON(w, out)
}

func (s *Server) getImage(id string) *imageEntry {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.images[id]
}

func (s *Server) handleImage(w http.ResponseWriter, r *http.Request) {
	e := s.getImage(r.URL.Query().Get("id"))
	if e == nil {
		http.NotFound(w, r)
		return
	}
	s.mu.Lock()
	if e.PNG == nil {
		e.PNG = core.EncodePNG(e.RGB.ToImage())
	}
	data := e.PNG
	s.mu.Unlock()
	w.Header().Set("Content-Type", "image/png")
	w.Write(data)
}

func (s *Server) handleDetect(w http.ResponseWriter, r *http.Request) {
	var req struct {
		ID          string  `json:"id"`
		Sensitivity float64 `json:"sensitivity"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		httpErr(w, 400, err.Error())
		return
	}
	e := s.getImage(req.ID)
	if e == nil {
		httpErr(w, 404, "image not found")
		return
	}
	writeJSON(w, toViewJSON(core.DetectViews(e.RGB, e.Alpha, req.Sensitivity)))
}

type viewReq struct {
	ImageID     string  `json:"imageId"`
	X           int     `json:"x"`
	Y           int     `json:"y"`
	W           int     `json:"w"`
	H           int     `json:"h"`
	Label       string  `json:"label"`
	Rot         int     `json:"rot"`
	Flip        bool    `json:"flip"`
	Sensitivity float64 `json:"sensitivity"`
}

func (s *Server) silhouette(v viewReq) (*core.Silhouette, error) {
	e := s.getImage(v.ImageID)
	if e == nil {
		return nil, fmt.Errorf("image %s not found", v.ImageID)
	}
	sens := v.Sensitivity
	if sens <= 0 {
		sens = 0.5
	}
	sil := core.ExtractSilhouette(e.RGB, e.Alpha, core.Rect{X: v.X, Y: v.Y, W: v.W, H: v.H}, sens)
	return sil.Transformed(v.Rot, v.Flip), nil
}

// handleSilhouette returns a preview of the (rotated/mirrored) crop with the
// background dimmed, so the user can check segmentation and orientation.
func (s *Server) handleSilhouette(w http.ResponseWriter, r *http.Request) {
	var v viewReq
	if err := json.NewDecoder(r.Body).Decode(&v); err != nil {
		httpErr(w, 400, err.Error())
		return
	}
	sil, err := s.silhouette(v)
	if err != nil {
		httpErr(w, 404, err.Error())
		return
	}
	img := sil.Crop
	maxDim := 220
	sc := math.Min(1, float64(maxDim)/float64(maxi(img.W, img.H)))
	tw, th := maxi(1, int(float64(img.W)*sc)), maxi(1, int(float64(img.H)*sc))
	small := img.Resize(tw, th)
	out := small.ToImage()
	for y := 0; y < th; y++ {
		sy := mini(sil.H-1, int(float64(y)/sc))
		for x := 0; x < tw; x++ {
			sx := mini(sil.W-1, int(float64(x)/sc))
			if !sil.Mask[sy*sil.W+sx] {
				i := (y*tw + x) * 4
				out.Pix[i] = out.Pix[i]/5 + 10
				out.Pix[i+1] = out.Pix[i+1]/5 + 40
				out.Pix[i+2] = out.Pix[i+2]/5 + 90
			}
		}
	}
	w.Header().Set("Content-Type", "image/png")
	w.Write(core.EncodePNG(out))
}

func maxi(a, b int) int {
	if a > b {
		return a
	}
	return b
}
func mini(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// ---------------------------------------------------------------- depth cache

type depthEntry struct {
	done chan struct{}
	data []float32
	err  error
}

func depthKey(v viewReq) string {
	return fmt.Sprintf("%s|%d|%d|%d|%d|%d|%v", v.ImageID, v.X, v.Y, v.W, v.H, v.Rot, v.Flip)
}

// depthFor returns the cached depth map for a view, computing it if needed.
// Only one network inference runs at a time; others wait their turn.
func (s *Server) depthFor(v viewReq, sil *core.Silhouette) ([]float32, error) {
	key := depthKey(v)
	s.mu.Lock()
	e, ok := s.depths[key]
	if !ok {
		e = &depthEntry{done: make(chan struct{})}
		s.depths[key] = e
		s.mu.Unlock()
		s.depthSem <- struct{}{}
		s.setProgress(fmt.Sprintf("Analysing depth of %s view", strings.Title(v.Label)), 0)
		e.data, e.err = depth.EstimateRGB(sil.Crop.Pix, sil.W, sil.H, func(f float64) {
			s.setProgress(fmt.Sprintf("Analysing depth of %s view", strings.Title(v.Label)), f)
		})
		<-s.depthSem
		close(e.done)
		return e.data, e.err
	}
	s.mu.Unlock()
	<-e.done
	return e.data, e.err
}

func (s *Server) setProgress(stage string, frac float64) {
	s.pmu.Lock()
	s.progStage, s.progFrac = stage, frac
	s.pmu.Unlock()
}

func (s *Server) handleProgress(w http.ResponseWriter, r *http.Request) {
	s.pmu.Lock()
	defer s.pmu.Unlock()
	writeJSON(w, map[string]interface{}{"stage": s.progStage, "frac": s.progFrac})
}

// handlePrepare starts depth analysis for a freshly labelled view in the
// background so it is ready by the time the user builds.
func (s *Server) handlePrepare(w http.ResponseWriter, r *http.Request) {
	var v viewReq
	if err := json.NewDecoder(r.Body).Decode(&v); err != nil {
		httpErr(w, 400, err.Error())
		return
	}
	w.WriteHeader(204)
	if v.Label == "" || v.Label == core.LabelIgnore {
		return
	}
	go func() {
		sil, err := s.silhouette(v)
		if err == nil {
			s.depthFor(v, sil)
		}
	}()
}

// ---------------------------------------------------------------- build

func (s *Server) handleBuild(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Views        []viewReq `json:"views"`
		MaxTriangles int       `json:"maxTriangles"`
		Style        string    `json:"style"`
		Detail       float64   `json:"detail"`
		UseDepth     bool      `json:"useDepth"`
		DepthScale   float64   `json:"depthScale"`
		Name         string    `json:"name"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		httpErr(w, 400, err.Error())
		return
	}
	if req.MaxTriangles > 2_000_000 {
		req.MaxTriangles = 2_000_000
	}
	if req.MaxTriangles > 0 && req.MaxTriangles < 12 {
		req.MaxTriangles = 12
	}
	s.buildMu.Lock() // one build at a time
	defer s.buildMu.Unlock()
	t0 := time.Now()
	var ins []core.ViewInput
	for _, v := range req.Views {
		if v.Label == "" || v.Label == core.LabelIgnore {
			continue
		}
		sil, err := s.silhouette(v)
		if err != nil {
			httpErr(w, 400, err.Error())
			return
		}
		in := core.ViewInput{Label: v.Label, Sil: sil}
		if req.UseDepth {
			d, err := s.depthFor(v, sil)
			if err != nil {
				log.Printf("depth unavailable: %v", err)
			} else {
				in.Depth = d
			}
		}
		ins = append(ins, in)
	}
	res, err := core.Build(ins, core.BuildOptions{
		MaxTriangles: req.MaxTriangles,
		Style:        req.Style,
		Detail:       req.Detail,
		DepthScale:   req.DepthScale,
		Progress:     func(stage string, f float64) { s.setProgress(stage, f) },
	})
	s.setProgress("", 0)
	if err != nil {
		httpErr(w, 400, err.Error())
		return
	}
	name := sanitizeName(req.Name)
	s.mu.Lock()
	id := s.newID("build")
	s.builds[id] = &buildEntry{Mesh: res.Mesh, Name: name}
	for k := range s.builds { // keep memory bounded
		if k != id && len(s.builds) > 6 {
			delete(s.builds, k)
		}
	}
	s.mu.Unlock()
	writeJSON(w, map[string]interface{}{
		"id":         id,
		"triangles":  len(res.Mesh.Tris),
		"vertices":   len(res.Mesh.Pos),
		"resolution": res.Resolution,
		"sourceTris": res.SourceTris,
		"style":      res.Style,
		"extents":    res.Extents,
		"views":      len(ins),
		"ms":         time.Since(t0).Milliseconds(),
	})
}

func sanitizeName(n string) string {
	n = strings.TrimSpace(n)
	var b strings.Builder
	for _, r := range n {
		if r == '_' || r == '-' || (r >= '0' && r <= '9') || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') {
			b.WriteRune(r)
		} else if r == ' ' {
			b.WriteRune('_')
		}
	}
	if b.Len() == 0 {
		return "Model"
	}
	return b.String()
}

func (s *Server) getBuild(id string) *buildEntry {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.builds[id]
}

// handleMesh streams per-corner positions and normals as float32 for the preview.
func (s *Server) handleMesh(w http.ResponseWriter, r *http.Request) {
	b := s.getBuild(r.URL.Query().Get("id"))
	if b == nil {
		http.NotFound(w, r)
		return
	}
	m := b.Mesh
	n := len(m.Tris) * 3
	buf := make([]byte, 4+n*6*4)
	binary.LittleEndian.PutUint32(buf, uint32(n))
	o := 4
	put := func(f float64) {
		binary.LittleEndian.PutUint32(buf[o:], math.Float32bits(float32(f)))
		o += 4
	}
	for _, t := range m.Tris {
		for c := 0; c < 3; c++ {
			p := m.Pos[t[c]]
			put(p[0])
			put(p[1])
			put(p[2])
		}
	}
	for i := 0; i < n; i++ {
		nn := m.Normals[i]
		put(nn[0])
		put(nn[1])
		put(nn[2])
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Write(buf)
}

func (s *Server) handleExport(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	b := s.getBuild(q.Get("id"))
	if b == nil {
		httpErr(w, 404, "build not found - build the model first")
		return
	}
	size, _ := strconv.ParseFloat(q.Get("size"), 64)
	if size <= 0 {
		size = 1
	}
	name := sanitizeName(q.Get("name"))
	if name == "Model" && b.Name != "" {
		name = b.Name
	}
	opts := core.ExportOptions{Name: name, SizeMeters: size, CenterOnBase: true}
	data := core.ExportFBX(b.Mesh, opts)
	if q.Get("download") == "1" || s.Save == nil {
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s.fbx"`, name))
		w.Write(data)
		return
	}
	path, err := s.Save(name + ".fbx")
	if err != nil {
		httpErr(w, 500, err.Error())
		return
	}
	if path == "" {
		writeJSON(w, map[string]interface{}{"cancelled": true})
		return
	}
	if !strings.HasSuffix(strings.ToLower(path), ".fbx") {
		path += ".fbx"
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		httpErr(w, 500, "could not write file: "+err.Error())
		return
	}
	log.Printf("exported %s (%d bytes)", path, len(data))
	writeJSON(w, map[string]interface{}{"path": path, "bytes": len(data)})
}
