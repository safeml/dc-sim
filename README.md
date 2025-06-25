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

# Conga modifications

Several new functions have been added to the Conga Helper :

- getLeafCongestionTable

- getAllCongestionTables

- setPortProbability

- setOverrideMode

- isOverrideMode

getLeafCongestionTable and getAllCongestionTables allow to view the congestion of each port.

**Example:** 

```cpp
auto table = congaRoutingHelper.getAllCongestionTables();
  
// print the congestion table for all leaf switches 
for (auto srcLeaf : table) {
  NS_LOG_INFO("###### Leaf src : " << srcLeaf.first);
  for (auto dstLeaf : srcLeaf.second) {
    NS_LOG_INFO("	-- dst : " << dstLeaf.first); 
    for (auto port : dstLeaf.second) {
      CongestionInfo congestion = port.second;
      NS_LOG_INFO("		port " << port.first << ", ce:" << congestion.CE);
    }
  }
}

// what is the worst congestion from leaf 0 to leaf 1 on port 9 ?
NS_LOG_INFO("Congestion leaf 1 -> 0 for port 9 : " << table[0][1][9].CE);
```

setPortProbability allows to set the probability of a new flowlet/flow being assigned to a port, it takes a list of ports with probabilities for each.
it only works in override mode (setOverrideMode(true))

**Example:**

```cpp
congaRoutingHelper.setOverrideMode(true); // necessary

PortChance p9 = {9, 0.8}; // 80% chance of a new flowlet being routed throught port 9
PortChance p10 = {10, 0.2}; // 20% chance of a new flowlet being routed throught port 10

// Assign those probabilities for traffic taking the route leaf 1 -> leaf 0 and leaf 0 -> leaf 1
congaRoutingHelper.setPortProbability(1, 0, std::vector({p9, p10})); 
congaRoutingHelper.setPortProbability(0, 1, std::vector({p9, p10}));
```

if the function setOverrideMode(true) have been used, the routing will not use the CONGA routing, instead using either the port probability when they are available (via the setPortProbability function) or ECMP when not.

For more informations please see the ipv4-conga-routing-helper.h file.
