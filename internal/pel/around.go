package pel

// Around copies the w x h samples at x, y of a plane, repeating the nearest
// sample inside for places outside.
func Around[T uint8 | uint16](dst []T, ds int, src []T, stride, x, y, w, h, width, height int) {
	before := min(max(-x, 0), w)      // places on the left of the plane
	inside := max(min(x+w, width), 0) // where the columns inside end
	inside = max(inside-max(x, 0), 0) // how many there are
	from, last := max(x, 0), -1
	for j := range h {
		row := dst[j*ds:][:w]
		at := min(max(y+j, 0), height-1)
		if at == last {
			copy(row, dst[(j-1)*ds:][:w])
			continue
		}
		last = at
		line := src[at*stride:][:width]
		for i := range before {
			row[i] = line[0]
		}
		if inside > 0 {
			copy(row[before:], line[from:from+inside])
		}
		tail := row[before+inside:]
		for i := range tail {
			tail[i] = line[width-1]
		}
	}
}
