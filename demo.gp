# Renders the matrices written by ./demo:
#   gnuplot demo.gp                      reads vae_recon.dat, vae_samples.dat
#   gnuplot -e "prefix='run1'" demo.gp   reads run1_recon.dat, run1_samples.dat
# Writes <prefix>_recon.png and <prefix>_samples.png. Tiles are 28 x 28 pixels, 10 per row.
# For a window instead of files, replace the `set terminal` / `set output` lines
# with e.g. `set terminal qt` (and add `pause mouse close` after each plot).

if (!exists("prefix")) prefix = "vae"

set terminal pngcairo size 1100,520 font ",13" noenhanced
unset key
unset colorbox
set palette gray
set cbrange [0:1]
set size ratio -1
set tics scale 0
set lmargin 22

# digits: column centres 14, 42, ..., 266
set xtics ("0" 14, "1" 42, "2" 70, "3" 98, "4" 126, "5" 154, "6" 182, "7" 210, "8" 238, "9" 266) offset 0,0.5
set xrange [-0.5:279.5]

# reconstructions: 4 rows of tiles
set output prefix."_recon.png"
set title "test digits through the encoder and decoder"
set yrange [111.5:-0.5]
set ytics ("original" 14, "binarized input" 42, "decoded (mean z)" 70, "decoded (sample z)" 98)
plot prefix."_recon.dat" matrix with image

# samples from the prior: 6 rows of tiles
set output prefix."_samples.png"
set title "decoded from z ~ N(0, I)"
set yrange [167.5:-0.5]
unset xtics
unset ytics
set lmargin 2
plot prefix."_samples.dat" matrix with image

unset output
