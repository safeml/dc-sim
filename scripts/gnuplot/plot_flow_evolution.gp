# Set the terminal type and output file
set terminal pngcairo size 1280,720 enhanced font 'Verdana,12'
set output 'flow_evolution.png'

# Set the plot title and labels
set title 'Flow evolution'
set xlabel 'Time'
set ylabel 'Flow number'

# Enable grid
set grid

#set style fill solid 0.8 border -1
set style fill solid
#set boxwidth 0.5 relative


# Define the data file and the data using a histogram
plot 'flow_evolution_ecmp.log' with boxes title 'Flow number ecmp', \
'flow_evolution_conga.log' with boxes title 'Flow number conga'

