# walk_cross_640x480.mp4

- sha256: `d3b1897fa818dcb7203f80874ed094a7f934e01db7f065e140c26f3c7e3ac087`
- 640x480, 30 fps, 557 frames (18.6 s). Fixed camera. One man stands at the left (about x = 0.15 of the width) for 12 s, then walks right and away from the camera.
- Used as `VIDEO_SOURCE` for integration tests with vertical lines `START_LINE=0.30,0,0.30,1`, `END_LINE=0.60,0,0.60,1` (the leading ankle stands at x = 153 px): the frozen part lets the server send `trial.ready` → `trial.go` before the walk starts. Speeds measured from it are not real walking speeds.
- Source: Mixkit video 35419 "Man walking on a park in autumn", https://assets.mixkit.co/videos/35419/35419-720.mp4 (Mixkit free license)
- Made with:

```bash
ffmpeg -i 35419-720.mp4 -filter_complex "[0:v]trim=start=4.0:end=4.04,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=12[a];[0:v]trim=start=4.0:end=10.5,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1[c];[c]fps=30,scale=640:360,pad=640:480:0:60,setsar=1[out]" -map "[out]" -an -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p walk_cross_640x480.mp4
```
