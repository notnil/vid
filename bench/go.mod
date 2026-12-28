module github.com/notnil/vid/bench

go 1.27.0

require (
	github.com/gen2brain/h264 v0.0.0-00010101000000-000000000000
	github.com/notnil/vid v0.0.0
	github.com/oops1/go.264 v0.0.0-00010101000000-000000000000
	github.com/thesyncim/goh264 v0.0.0-00010101000000-000000000000
)

require github.com/ebitengine/purego v0.9.0 // indirect

replace github.com/notnil/vid => ../

replace github.com/gen2brain/h264 => /home/user/rivals/gen2brain_h264

replace github.com/oops1/go.264 => /home/user/rivals/oops1_go.264

replace github.com/thesyncim/goh264 => /home/user/rivals/thesyncim_goh264
