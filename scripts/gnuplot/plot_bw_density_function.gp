# Set the terminal type and output file
set terminal pngcairo size 1280,720 enhanced font 'Verdana,12'
set output 'density_plot_bw.png'

# Set the plot title and labels
set title 'Probability Density Function (PDF) of Flow Throughput'
set xlabel 'Throughput'
set ylabel 'Density'

# Enable grid
set grid

set style fill solid 0.8 border -1
#set boxwidth 0.5 relative


# Define the data file and the data using a histogram
binwidth = 100.0
bin(x, width) = width*floor(x/width)
plot 'results_conga.log' using (bin($5, binwidth)):(1.0) smooth frequency with boxes title 'PDF conga', \
'results_ecmp.log' using (bin($5, binwidth)):(1.0) smooth frequency with boxes title 'PDF ecmp'

