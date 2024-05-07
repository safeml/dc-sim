# NS3 Simulator for routing protocols
## Run the simulator
If this is the first time you must build ns3:

`./ns3 configure --build-profile=debug #if you want to debug the program`

`./ns3 configure --build-profile=optimized --enable-logs #if you just want to run the simulations`

Then build it with 

`./ns3 build`

To run the scenario "dc-sim" use the following command:

`time ./ns3 run dc-sim --command-template="%s --spineCount=2 --leafCount=2 --serverCount=8 --linkCount=1 --FlowLaunchEndTime=100 --EndTime=600 --spineLeafCapacity=10 --leafServerCapacity=5 --runMode=Conga --transportProt=Tcp --randomSeed=1 --load=0.2 --firstLinkAsymetric=true --asymReduction=2 --enableFlowFile=false"`

This is just an example, for automated test use the script call launch-sim.sh at the root of directory, then you will visualize the results by going into the "results directory.


