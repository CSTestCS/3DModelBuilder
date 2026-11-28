package main

import "image"

type imageNRGBA = image.NRGBA

func newNRGBA(w, h int) *image.NRGBA { return image.NewNRGBA(image.Rect(0, 0, w, h)) }
