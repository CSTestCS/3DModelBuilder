package core

import "math"

// buildTexture creates a texture atlas from the view images and assigns
// per-corner UVs by projecting each triangle into the view that faces it best.
func buildTexture(m *Mesh, views []*preparedView, E Vec3, tile int) {
	if tile <= 0 {
		tile = 512
	}
	k := len(views)
	cols := int(math.Ceil(math.Sqrt(float64(k))))
	rows := (k + cols - 1) / cols
	W, H := cols*tile, rows*tile
	atlas := NewRGB(W, H)
	for i, v := range views {
		tx, ty := (i%cols)*tile, (i/cols)*tile
		t := fillBackground(v.sil, tile)
		for y := 0; y < tile; y++ {
			copy(atlas.Pix[((ty+y)*W+tx)*3:((ty+y)*W+tx+tile)*3], t.Pix[y*tile*3:(y+1)*tile*3])
		}
	}
	m.Texture = atlas
	m.UV = make([][2]float64, 3*len(m.Tris))
	half := 0.5
	for ti, t := range m.Tris {
		n := m.FaceNormal(ti).Norm()
		best, bestD := 0, math.Inf(-1)
		for i, v := range views {
			if d := n.Dot(v.ax.dir); d > bestD {
				best, bestD = i, d
			}
		}
		v := views[best]
		tx, ty := float64((best%cols)*tile), float64((best/cols)*tile)
		for c := 0; c < 3; c++ {
			p := m.Pos[t[c]]
			px, py := v.toPixel(p[v.ax.uAxis], p[v.ax.vAxis], E)
			px = clampf(px, half, float64(v.sil.W)-half)
			py = clampf(py, half, float64(v.sil.H)-half)
			ax := tx + px/float64(v.sil.W)*float64(tile)
			ay := ty + py/float64(v.sil.H)*float64(tile)
			m.UV[3*ti+c] = [2]float64{ax / float64(W), 1 - ay/float64(H)}
		}
	}
}

// fillBackground resizes the view crop to tile x tile and replaces background
// pixels with colours bled outward from the silhouette, so texture sampling
// near silhouette edges does not pick up the sheet background.
func fillBackground(s *Silhouette, tile int) *RGB {
	img := s.Crop.Resize(tile, tile)
	known := make([]bool, tile*tile)
	any := false
	for y := 0; y < tile; y++ {
		sy := mini(s.H-1, int((float64(y)+0.5)/float64(tile)*float64(s.H)))
		for x := 0; x < tile; x++ {
			sx := mini(s.W-1, int((float64(x)+0.5)/float64(tile)*float64(s.W)))
			known[y*tile+x] = s.Mask[sy*s.W+sx]
			any = any || known[y*tile+x]
		}
	}
	if !any {
		return img
	}
	// shrink the known region by one pixel to drop anti-aliased fringe
	known = Erode(known, tile, tile, 1)
	cur := known
	for pass := 0; pass < 64; pass++ {
		next := append([]bool(nil), cur...)
		changed := false
		for y := 0; y < tile; y++ {
			for x := 0; x < tile; x++ {
				i := y*tile + x
				if cur[i] {
					continue
				}
				var r, g, b, n int
				for dy := -1; dy <= 1; dy++ {
					for dx := -1; dx <= 1; dx++ {
						xx, yy := x+dx, y+dy
						if xx < 0 || yy < 0 || xx >= tile || yy >= tile {
							continue
						}
						j := yy*tile + xx
						if cur[j] {
							r += int(img.Pix[j*3])
							g += int(img.Pix[j*3+1])
							b += int(img.Pix[j*3+2])
							n++
						}
					}
				}
				if n > 0 {
					img.Pix[i*3] = uint8(r / n)
					img.Pix[i*3+1] = uint8(g / n)
					img.Pix[i*3+2] = uint8(b / n)
					next[i] = true
					changed = true
				}
			}
		}
		cur = next
		if !changed {
			break
		}
	}
	return img
}
