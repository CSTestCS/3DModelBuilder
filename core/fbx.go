package core

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"math"
	"time"
)

// Binary FBX 7.4 writer (the format read by Blender, Maya, 3ds Max, Unity,
// Unreal and the Autodesk FBX SDK).

type fbxNode struct {
	name     string
	props    []interface{}
	children []*fbxNode
}

type fbxRaw []byte

func node(name string, props ...interface{}) *fbxNode { return &fbxNode{name: name, props: props} }

func (n *fbxNode) add(c ...*fbxNode) *fbxNode {
	n.children = append(n.children, c...)
	return n
}

type fbxWriter struct {
	buf bytes.Buffer
}

func (w *fbxWriter) u32(v uint32) { binary.Write(&w.buf, binary.LittleEndian, v) }

func encodeProp(b *bytes.Buffer, p interface{}) {
	le := binary.LittleEndian
	arr := func(code byte, count int, data []byte) {
		b.WriteByte(code)
		binary.Write(b, le, uint32(count))
		if len(data) > 128 {
			var z bytes.Buffer
			zw, _ := zlib.NewWriterLevel(&z, zlib.BestSpeed)
			zw.Write(data)
			zw.Close()
			binary.Write(b, le, uint32(1))
			binary.Write(b, le, uint32(z.Len()))
			b.Write(z.Bytes())
			return
		}
		binary.Write(b, le, uint32(0))
		binary.Write(b, le, uint32(len(data)))
		b.Write(data)
	}
	switch v := p.(type) {
	case bool:
		b.WriteByte('C')
		if v {
			b.WriteByte(1)
		} else {
			b.WriteByte(0)
		}
	case int16:
		b.WriteByte('Y')
		binary.Write(b, le, v)
	case int32:
		b.WriteByte('I')
		binary.Write(b, le, v)
	case int:
		b.WriteByte('I')
		binary.Write(b, le, int32(v))
	case int64:
		b.WriteByte('L')
		binary.Write(b, le, v)
	case float32:
		b.WriteByte('F')
		binary.Write(b, le, v)
	case float64:
		b.WriteByte('D')
		binary.Write(b, le, v)
	case string:
		b.WriteByte('S')
		binary.Write(b, le, uint32(len(v)))
		b.WriteString(v)
	case fbxRaw:
		b.WriteByte('R')
		binary.Write(b, le, uint32(len(v)))
		b.Write(v)
	case []float64:
		var d bytes.Buffer
		binary.Write(&d, le, v)
		arr('d', len(v), d.Bytes())
	case []int32:
		var d bytes.Buffer
		binary.Write(&d, le, v)
		arr('i', len(v), d.Bytes())
	case []int64:
		var d bytes.Buffer
		binary.Write(&d, le, v)
		arr('l', len(v), d.Bytes())
	default:
		panic("fbx: unsupported property type")
	}
}

var nullRecord = make([]byte, 13)

func (w *fbxWriter) writeNode(n *fbxNode) {
	start := w.buf.Len()
	w.u32(0) // end offset placeholder
	w.u32(uint32(len(n.props)))
	var pb bytes.Buffer
	for _, p := range n.props {
		encodeProp(&pb, p)
	}
	w.u32(uint32(pb.Len()))
	w.buf.WriteByte(byte(len(n.name)))
	w.buf.WriteString(n.name)
	w.buf.Write(pb.Bytes())
	if len(n.children) > 0 {
		for _, c := range n.children {
			w.writeNode(c)
		}
		w.buf.Write(nullRecord)
	} else if len(n.props) == 0 {
		w.buf.Write(nullRecord)
	}
	binary.LittleEndian.PutUint32(w.buf.Bytes()[start:], uint32(w.buf.Len()))
}

func p70(name, typ, typ2, flags string, vals ...interface{}) *fbxNode {
	props := []interface{}{name, typ, typ2, flags}
	props = append(props, vals...)
	return node("P", props...)
}

// ExportOptions for FBX.
type ExportOptions struct {
	Name         string
	SizeMeters   float64 // length of the longest side in metres
	TextureFile  string  // relative filename of the texture PNG ("" = none)
	TexturePNG   []byte  // embedded texture content (optional)
	CenterOnBase bool    // place the model so it stands on the ground plane
}

// ExportFBX serialises the mesh to binary FBX 7.4.
func ExportFBX(m *Mesh, opt ExportOptions) []byte {
	if opt.Name == "" {
		opt.Name = "Model"
	}
	if opt.SizeMeters <= 0 {
		opt.SizeMeters = 1
	}
	lo, hi := m.Bounds()
	ext := math.Max(hi[0]-lo[0], math.Max(hi[1]-lo[1], hi[2]-lo[2]))
	// work in centimetres (FBX default unit), UnitScaleFactor = 1
	s := opt.SizeMeters * 100 / ext
	center := lo.Add(hi).Scale(0.5)
	if opt.CenterOnBase {
		center[1] = lo[1]
	}
	verts := make([]float64, 0, len(m.Pos)*3)
	for _, p := range m.Pos {
		q := p.Sub(center).Scale(s)
		verts = append(verts, q[0], q[1], q[2])
	}
	pvi := make([]int32, 0, len(m.Tris)*3)
	for _, t := range m.Tris {
		pvi = append(pvi, t[0], t[1], -t[2]-1)
	}
	const (
		idGeom  int64 = 1000001
		idModel int64 = 1000002
		idMat   int64 = 1000003
		idTex   int64 = 1000004
		idVideo int64 = 1000005
	)
	name := opt.Name
	geom := node("Geometry", idGeom, name+"\x00\x01Geometry", "Mesh").add(
		node("Properties70"),
		node("GeometryVersion", int32(124)),
		node("Vertices", verts),
		node("PolygonVertexIndex", pvi),
	)
	layer := node("Layer", int32(0)).add(node("Version", int32(100)))
	if len(m.Normals) == len(m.Tris)*3 {
		nrm := make([]float64, 0, len(m.Normals)*3)
		for _, n := range m.Normals {
			nrm = append(nrm, n[0], n[1], n[2])
		}
		geom.add(node("LayerElementNormal", int32(0)).add(
			node("Version", int32(101)),
			node("Name", ""),
			node("MappingInformationType", "ByPolygonVertex"),
			node("ReferenceInformationType", "Direct"),
			node("Normals", nrm),
		))
		layer.add(node("LayerElement").add(node("Type", "LayerElementNormal"), node("TypedIndex", int32(0))))
	}
	hasUV := len(m.UV) == len(m.Tris)*3
	if hasUV {
		uv := make([]float64, 0, len(m.UV)*2)
		idx := make([]int32, len(m.UV))
		for i, t := range m.UV {
			uv = append(uv, t[0], t[1])
			idx[i] = int32(i)
		}
		geom.add(node("LayerElementUV", int32(0)).add(
			node("Version", int32(101)),
			node("Name", "UVMap"),
			node("MappingInformationType", "ByPolygonVertex"),
			node("ReferenceInformationType", "IndexToDirect"),
			node("UV", uv),
			node("UVIndex", idx),
		))
		layer.add(node("LayerElement").add(node("Type", "LayerElementUV"), node("TypedIndex", int32(0))))
	}
	geom.add(node("LayerElementMaterial", int32(0)).add(
		node("Version", int32(101)),
		node("Name", ""),
		node("MappingInformationType", "AllSame"),
		node("ReferenceInformationType", "IndexToDirect"),
		node("Materials", []int32{0}),
	))
	layer.add(node("LayerElement").add(node("Type", "LayerElementMaterial"), node("TypedIndex", int32(0))))
	geom.add(layer)

	model := node("Model", idModel, name+"\x00\x01Model", "Mesh").add(
		node("Version", int32(232)),
		node("Properties70").add(
			p70("Lcl Translation", "Lcl Translation", "", "A", 0.0, 0.0, 0.0),
			p70("Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0),
			p70("Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0),
			p70("DefaultAttributeIndex", "int", "Integer", "", int32(0)),
			p70("InheritType", "enum", "", "", int32(1)),
		),
		node("Shading", true),
		node("Culling", "CullingOff"),
	)
	mat := node("Material", idMat, name+"_Material\x00\x01Material", "").add(
		node("Version", int32(102)),
		node("ShadingModel", "phong"),
		node("MultiLayer", int32(0)),
		node("Properties70").add(
			p70("DiffuseColor", "Color", "", "A", 0.8, 0.8, 0.8),
			p70("DiffuseFactor", "Number", "", "A", 1.0),
			p70("SpecularColor", "Color", "", "A", 0.2, 0.2, 0.2),
			p70("SpecularFactor", "Number", "", "A", 0.2),
			p70("Shininess", "Number", "", "A", 20.0),
			p70("ShininessExponent", "Number", "", "A", 20.0),
			p70("Opacity", "Number", "", "A", 1.0),
		),
	)
	objects := node("Objects").add(geom, model, mat)
	conns := node("Connections").add(
		node("C", "OO", idModel, int64(0)),
		node("C", "OO", idGeom, idModel),
		node("C", "OO", idMat, idModel),
	)
	texCount := 0
	if hasUV && opt.TextureFile != "" {
		texCount = 1
		video := node("Video", idVideo, name+"_Texture\x00\x01Video", "Clip").add(
			node("Type", "Clip"),
			node("Properties70").add(p70("Path", "KString", "XRefUrl", "", opt.TextureFile)),
			node("UseMipMap", int32(0)),
			node("Filename", opt.TextureFile),
			node("RelativeFilename", opt.TextureFile),
		)
		if len(opt.TexturePNG) > 0 {
			video.add(node("Content", fbxRaw(opt.TexturePNG)))
		}
		tex := node("Texture", idTex, name+"_Texture\x00\x01Texture", "").add(
			node("Type", "TextureVideoClip"),
			node("Version", int32(202)),
			node("TextureName", name+"_Texture\x00\x01Texture"),
			node("Properties70").add(
				p70("UseMaterial", "bool", "", "", int32(1)),
			),
			node("Media", name+"_Texture\x00\x01Video"),
			node("FileName", opt.TextureFile),
			node("RelativeFilename", opt.TextureFile),
			node("ModelUVTranslation", 0.0, 0.0),
			node("ModelUVScaling", 1.0, 1.0),
			node("Texture_Alpha_Source", "None"),
			node("Cropping", int32(0), int32(0), int32(0), int32(0)),
		)
		objects.add(video, tex)
		conns.add(
			node("C", "OP", idTex, idMat, "DiffuseColor"),
			node("C", "OO", idVideo, idTex),
		)
	}

	now := time.Now()
	header := node("FBXHeaderExtension").add(
		node("FBXHeaderVersion", int32(1003)),
		node("FBXVersion", int32(7400)),
		node("CreationTimeStamp").add(
			node("Version", int32(1000)),
			node("Year", int32(now.Year())),
			node("Month", int32(now.Month())),
			node("Day", int32(now.Day())),
			node("Hour", int32(now.Hour())),
			node("Minute", int32(now.Minute())),
			node("Second", int32(now.Second())),
			node("Millisecond", int32(0)),
		),
		node("Creator", "3D Model Builder"),
	)
	global := node("GlobalSettings").add(
		node("Version", int32(1000)),
		node("Properties70").add(
			p70("UpAxis", "int", "Integer", "", int32(1)),
			p70("UpAxisSign", "int", "Integer", "", int32(1)),
			p70("FrontAxis", "int", "Integer", "", int32(2)),
			p70("FrontAxisSign", "int", "Integer", "", int32(1)),
			p70("CoordAxis", "int", "Integer", "", int32(0)),
			p70("CoordAxisSign", "int", "Integer", "", int32(1)),
			p70("OriginalUpAxis", "int", "Integer", "", int32(1)),
			p70("OriginalUpAxisSign", "int", "Integer", "", int32(1)),
			p70("UnitScaleFactor", "double", "Number", "", 1.0),
			p70("OriginalUnitScaleFactor", "double", "Number", "", 1.0),
		),
	)
	defs := node("Definitions").add(
		node("Version", int32(100)),
		node("Count", int32(5+2*texCount)),
		node("ObjectType", "GlobalSettings").add(node("Count", int32(1))),
		node("ObjectType", "Model").add(node("Count", int32(1))),
		node("ObjectType", "Geometry").add(node("Count", int32(1))),
		node("ObjectType", "Material").add(node("Count", int32(1))),
	)
	if texCount > 0 {
		defs.add(
			node("ObjectType", "Texture").add(node("Count", int32(1))),
			node("ObjectType", "Video").add(node("Count", int32(1))),
		)
	}
	docs := node("Documents").add(
		node("Count", int32(1)),
		node("Document", int64(1000000), "Scene", "Scene").add(
			node("Properties70"),
			node("RootNode", int64(0)),
		),
	)

	w := &fbxWriter{}
	w.buf.WriteString("Kaydara FBX Binary  \x00")
	w.buf.Write([]byte{0x1A, 0x00})
	w.u32(7400)
	for _, n := range []*fbxNode{header, node("FileId", fbxRaw(fileID)), node("CreationTime", "1970-01-01 10:00:00:000"),
		node("Creator", "3D Model Builder"), global, docs, node("References"), defs, objects, conns} {
		w.writeNode(n)
	}
	w.buf.Write(nullRecord)
	// footer
	w.buf.Write(footerID)
	w.buf.Write([]byte{0, 0, 0, 0})
	ofs := w.buf.Len()
	pad := ((ofs + 15) &^ 15) - ofs
	if pad == 0 {
		pad = 16
	}
	w.buf.Write(make([]byte, pad))
	w.u32(7400)
	w.buf.Write(make([]byte, 120))
	w.buf.Write(footerMagic)
	return w.buf.Bytes()
}

var (
	fileID      = []byte{0x28, 0xb3, 0x2a, 0xeb, 0xb6, 0x24, 0xcc, 0xc2, 0xbf, 0xc8, 0xb0, 0x2a, 0xa9, 0x2b, 0xfc, 0xf1}
	footerID    = []byte{0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e}
	footerMagic = []byte{0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b}
)
