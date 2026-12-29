package fdct

func sineScalar(v *Lanes, lg, n int) {
	for l := range n {
		switch lg {
		case 2:
			sine4(v, l)
		case 3:
			sine8(v, l)
		default:
			sine16(v, l)
		}
	}
}
