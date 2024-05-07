# Set the terminal type and output file
set terminal pngcairo size 1280,720 enhanced font 'Verdana,12'
set output 'density_plot.png'

# Set the plot title and labels
set title 'Probability Density Function (PDF) of X'
set xlabel 'X'
set ylabel 'Density'

set xrange [0:3000000]

# Enable grid
set grid

# Define the data file and the data using a histogram
binwidth = 100000.0
bin(x, width) = width*floor(x/width)
plot 'gen_ecmp.log' using (bin($1, binwidth)):(1.0) smooth frequency with boxes title 'PDF', \
'results_conga.log' using (bin($3, binwidth)):(1.0) smooth frequency with l title 'PDF conga', \
'results_ecmp.log' using (bin($3, binwidth)):(1.0) smooth frequency with l title 'PDF ecmp'

